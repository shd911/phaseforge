// One bounded operation via SSH. No listener. Transport is bound to a reviewed measurement.
import CryptoKit
import Foundation
import Darwin
import AppKit

private enum Query: String {
    case volume = "Volume", play = "Play", stop = "Stop"
    case playlist = "PlaylistGet", add = "PlaylistAdd", remove = "PlaylistRemove"
    case list = "MatrixListProfiles", select = "MatrixSetProfile"
    case info = "GetInfo", status = "Status", state = "State", profile = "MatrixGetProfile"
}
private enum Failure: Error { case socket, xml }
private func api(_ query: Query, _ value: String? = nil) throws -> XMLElement {
    let fd = socket(AF_INET, SOCK_STREAM, 0)
    guard fd >= 0 else { throw Failure.socket }
    defer { close(fd) }
    var timeout = timeval(tv_sec: 2, tv_usec: 0)
    for option in [SO_RCVTIMEO, SO_SNDTIMEO] {
        guard setsockopt(fd, SOL_SOCKET, option, &timeout, socklen_t(MemoryLayout.size(ofValue:timeout))) == 0 else { throw Failure.socket }
    }
    var addr = sockaddr_in()
    addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
    addr.sin_family = sa_family_t(AF_INET)
    addr.sin_port = UInt16(4321).bigEndian
    addr.sin_addr.s_addr = inet_addr("127.0.0.1")
    let connected = withUnsafePointer(to:&addr) { ptr in
        ptr.withMemoryRebound(to:sockaddr.self,capacity:1) { connect(fd,$0,socklen_t(MemoryLayout<sockaddr_in>.size)) }
    }
    guard connected == 0 else { throw Failure.socket }
    let command = XMLElement(name:query.rawValue)
    var attrs:[String:String] = [:]
    switch query {
    case .playlist: attrs=["picture":"0"]
    case .add: attrs=["uri":value ?? "", "queued":"0", "clear":"0", "start":"0", "freewheel":"0"]
    case .remove: attrs=["index":value ?? ""]
    default: if let v=value {attrs=["value":v]}
    }
    for (key,v) in attrs { command.addAttribute(XMLNode.attribute(withName:key,stringValue:v) as! XMLNode) }
    let request = Array("<?xml version=\"1.0\" encoding=\"utf-8\"?>\(command.xmlString(options:.nodeCompactEmptyElement))\n".utf8)
    guard send(fd,request,request.count,0) == request.count else { throw Failure.socket }
    let end = ProcessInfo.processInfo.systemUptime + 2
    var buf = [UInt8](repeating:0,count:4096)
    var data = Data()
    while data.count < 262144 && ProcessInfo.processInfo.systemUptime < end {
        let size = recv(fd,&buf,buf.count,0)
        if size <= 0 { break }
        data.append(contentsOf:buf.prefix(size))
        if data.last == 10 { break }
    }
    guard data.count < 262144, let root = try parse(data), root.name == query.rawValue else { throw Failure.xml }
    return root
}
private func fields(_ root: XMLElement) -> [String:String] {
    let fields = ["product", "version", "state", "active_channels", "active_rate", "matrix_profile", "value", "volume", "tracks_total","queued","convolution","repeat","random"]
    var result:[String:String] = [:]
    for key in fields {
        if let s = root.attribute(forName:key)?.stringValue {result[key] = String(s.prefix(240))}
    }
    return result
}
private func parse(_ bytes: Data) throws -> XMLElement? {
    guard let text = String(data:bytes, encoding:.utf8), !text.contains("<!DOCTYPE"), !text.contains("<!ENTITY") else { throw Failure.xml }
    return try XMLDocument(data:bytes, options:[.nodeLoadExternalEntitiesNever]).rootElement()
}
private let home = FileManager.default.homeDirectoryForCurrentUser
private func readFile(_ url: URL, max: Int) -> Data? {
    guard let attrs = try? url.resourceValues(forKeys:[.isRegularFileKey,.isSymbolicLinkKey,.fileSizeKey]),
          attrs.isRegularFile == true, attrs.isSymbolicLink == false, let n = attrs.fileSize, n > 0, n <= max else { return nil }
    return try? Data(contentsOf:url)
}
private func settings(_ root: XMLElement?) -> [String:Any]? {
    guard let root = root,
          let engine = root.elements(forName:"engine").first,
          let matrix = engine.elements(forName:"matrix").first else {return nil}
    func field(_ element:XMLElement,_ name:String) -> String {
        String((element.attribute(forName:name)?.stringValue ?? "").prefix(240))
    }
    var empty:[Int] = []
    for line in matrix.elements(forName:"pipeline") {
        if let ch = Int(field(line,"channel")), (0..<256).contains(ch),
           Double(field(line,"gain")) != -200 && field(line,"process").isEmpty && !field(line,"source").isEmpty {empty.append(ch+1)}
    }
    return ["channels":field(engine,"channels"),"matrix":field(matrix,"name"),
            "enabled":field(matrix,"enabled") == "1","unprocessed":empty]
}
private struct Receipt: Decodable {
    let folder: String
    let names: [String]
    let hashes: [String:String]
    let sweepSha:String?
    let outputs, reference, sweep: Int
    let gain: Double
    let channels, opposite: [[Int]]
    let defaults: [Int]
}
private struct Request: Decodable {
    let receipt: Receipt?
    let apply,restore,sweepHash:String?
    let action:String?
    let level,expectedLevel:Double?
    let select: Int?
    let previous, queueCommit: String?
    let sweepRate, sweepChannel: Int?
}
private struct Warning: Error {
    let message: String
    init(_ message: String) { self.message = message }
}
private func attr(_ e: XMLElement, _ key: String) -> String? {
    e.attribute(forName:key)?.stringValue
}
private func verify(_ p: Receipt) throws {
    let root = home.appendingPathComponent("Library/CloudStorage").path + "/"
    let parts = p.folder.dropFirst(root.count).components(separatedBy:"/")
    let tag = parts.last ?? ""
    let n = p.channels.count
    guard p.folder.hasPrefix(root), parts.count >= 5,
          p.folder.rangeOfCharacter(from:.controlCharacters) == nil,
          parts[0].hasPrefix("GoogleDrive-"), parts[parts.count-2] == "HQPlayer",
          !parts.contains(where: { $0.isEmpty || $0 == "." || $0 == ".." }),
          tag.range(of: #"^PF-[0-9]{8}-[0-9]{6}-[0-9]{6}$"#, options:.regularExpression) != nil,
          (1...32).contains(n), p.names.count == n+1, p.names[0] == tag+"-MUTE",
          (2...128).contains(p.outputs), (1...p.outputs).contains(p.reference),
          (0...1).contains(p.sweep), (-100...0).contains(p.gain),
          p.hashes.count == n+2 else { throw Warning("Проверьте адрес пакета и схему ЦАП.") }
    let side = p.names[1].hasPrefix(tag+"-L-") ? "L" : "R"
    guard p.opposite.count == n, p.defaults.count == p.outputs,
          p.defaults.allSatisfy({ (0...1).contains($0) }) else { throw Failure.xml }
    var used = Set<Int>()
    for (i, channels) in p.channels.enumerated() {
        guard p.names[i+1] == tag+"-"+side+String(format:"-%02d",i+1),
              !channels.isEmpty, !channels.contains(p.reference), (channels+p.opposite[i]).allSatisfy({ (1...p.outputs).contains($0) && used.insert($0).inserted })
        else { throw Warning("Проверьте полосы и референс.") }
    }
    let files = ["settings-with-profiles.xml","protection/ref.wav"] + (1...n).map{ String(format:"protection/%02d.wav",$0) }
    for file in files {
        let url = URL(fileURLWithPath:p.folder).appendingPathComponent(file)
        let resolved = home.resolvingSymlinksInPath().appendingPathComponent("Library/CloudStorage")
            .appendingPathComponent(parts.joined(separator:"/")).appendingPathComponent(file)
        guard url.resolvingSymlinksInPath().path == resolved.path,
              let data = readFile(url, max:file.hasSuffix(".xml") ? 10*1024*1024 : 34*1024*1024)
        else { throw Warning("Проверьте синхронизацию и доступ на Mac · "+file) }
        guard SHA256.hash(data:data).map({String(format:"%02x",$0)}).joined() == p.hashes[file]
        else { throw Warning("Не совпадает SHA-256 · "+file) }
    }
}

// Compare the effective routing, including silent rows. Desktop may rewrite
// gains with two decimals, normalize Unicode, and add quotes around paths.
// HQPlayer writes its default, disabled processors when Pipeline closes.
private func checkPostProcess(_ e:XMLElement,_ title:String) throws {
    let blocks=e.elements(forName:"post_process")
    guard blocks.count<=1 else { throw Warning(title+" · повтор post_process.") }
    guard let block=blocks.first else {return}
    guard (block.attributes ?? []).isEmpty else {throw Warning(title+" · лишние параметры post_process.")}
    var seen=Set<String>()
    for child in block.children ?? [] {
        if child.kind == .text && (child.stringValue ?? "").trimmingCharacters(in:.whitespacesAndNewlines).isEmpty {continue}
        guard let plugin=child as? XMLElement,plugin.name=="plugin",plugin.childCount==0,
              let type=attr(plugin,"type"),["bauer","loudness","correction"].contains(type) else {
            throw Warning(title+" · неизвестная обработка в post_process.")
        }
        guard seen.insert(type).inserted else {throw Warning(title+" · повтор эффекта "+type+".")}
        guard attr(plugin,"enabled")=="0" else {
            throw Warning(title+" · "+type+" не отключён. Проверьте Matrix Pipeline.")
        }
    }
}
private func checkMatrix(_ e:XMLElement,_ p:Receipt,_ index:Int,_ title:String) throws {
    guard (e.namespaces ?? []).isEmpty,(e.children ?? []).allSatisfy({(($0 as? XMLElement)?.namespaces ?? []).isEmpty}) else {throw Warning(title+" · XML namespace.")}
    let keys:Set<String>=e.name=="matrix" ? ["engine","expand_hf","iir2fir","name","enabled"] : ["engine","expand_hf","iir2fir","name"]
    guard (e.attributes ?? []).allSatisfy({keys.contains($0.name ?? "")}) else {throw Warning(title+" · неизвестный атрибут матрицы.")}
    let lines=e.elements(forName:"pipeline")
    let allowed=Set(["channel","mixdown","source","gain","process"])
    guard lines.count>=p.outputs,lines.count<=128 else {
        throw Warning("\(title) · строк \(lines.count), требуется от \(p.outputs) до 128.")
    }
    guard (e.children ?? []).allSatisfy({ $0.kind == .text ? ($0.stringValue ?? "").trimmingCharacters(in:.whitespacesAndNewlines).isEmpty : $0.kind == .element && ["pipeline","post_process"].contains($0.name ?? "") }) else {
        throw Warning(title+" · неизвестный элемент матрицы.")
    }
    for (key,value) in [("engine","1"),("expand_hf","0"),("iir2fir","0")] where attr(e,key) != value {
        throw Warning("\(title) · \(key) должен быть \(value).")
    }
    try checkPostProcess(e,title)
    var seen=Set<Int>()
    for (i,line) in lines.enumerated() {
        guard let ch=Int(attr(line,"channel") ?? ""),(0..<lines.count).contains(ch),seen.insert(ch).inserted else {
            throw Warning("\(title) · строка \(i+1). Номер выхода неверен или повторяется.")
        }
        let out=ch+1
        let whereAt="\(title) · выход \(out) · "
        guard (line.attributes ?? []).allSatisfy({allowed.contains($0.name ?? "")}),line.childCount==0 else {
            throw Warning(whereAt+"лишние параметры обработки.")
        }
        guard attr(line,"mixdown")==String(ch) else {throw Warning(whereAt+"проверьте Mix Ch, ожидается \(out).")}
        let ref=out==p.reference
        let near=p.channels.firstIndex(where:{$0.contains(out)})
        let far=p.opposite.firstIndex(where:{$0.contains(out)})
        let enabled=index>0 && (ref || near==index-1)
        let target=enabled ? p.gain : -200
        guard let gain=Double(attr(line,"gain") ?? ""),gain.isFinite else {throw Warning(whereAt+"неверный Gain.")}
        guard enabled ? abs(gain-target)<=0.005001 : gain == -200 else {
            throw Warning(whereAt+"Gain \(gain) дБ, ожидается \(target) дБ.")
        }
        let expectedSource:Int
        let file:String?
        if ref || near != nil || far != nil {
            expectedSource=near != nil ? p.sweep : 1-p.sweep
            if ref {file="ref.wav"}
            else if let band=near ?? far {file=String(format:"%02d.wav",band+1)}
            else {throw Failure.xml}
        } else {
            expectedSource=ch<p.outputs ? p.defaults[ch] : ch%2
            file=nil
        }
        guard let source=Int(attr(line,"source") ?? ""),(0..<128).contains(source) else {throw Warning(whereAt+"неверный Source Ch.")}
        guard source==expectedSource else {throw Warning(whereAt+"Source Ch \(source+1), ожидается \(expectedSource+1).")}
        guard let process=attr(line,"process") else {throw Warning(whereAt+"нет поля Process.")}
        if let file=file {
            let path=p.folder+"/protection/"+file
            guard process==path || process=="\""+path+"\"" else {
                throw Warning(whereAt+(process.isEmpty ? "нет ФВЧ " : "не совпадает путь к ФВЧ ")+file+".")
            }
        } else if !process.isEmpty {throw Warning(whereAt+"лишняя обработка Process.")}
    }
}
private func validateImport(_ root:XMLElement?, _ p:Receipt) throws {
    guard let engines=root?.elements(forName:"engine"),engines.count==1,let engine=engines.first else {
        throw Warning("Не удалось прочитать единственный engine в настройках HQPlayer.")
    }
    guard attr(engine,"channels")==String(p.outputs) else {
        throw Warning("Проверьте число каналов HQPlayer. Ожидается \(p.outputs).")
    }
    let matrices=engine.elements(forName:"matrix")
    guard matrices.count==1,let matrix=matrices.first,attr(matrix,"enabled")=="1" else {
        throw Warning("Стартовая матрица отсутствует, выключена или повторяется.")
    }
    try checkMatrix(matrix,p,0,"Стартовая матрица MUTE")
    guard engine.elements(forName:"convolution").allSatisfy({attr($0,"enabled")=="0" ||
        (($0.attributes ?? []).isEmpty && $0.childCount==0)}) else {throw Warning("В настройках включена отдельная Convolution.")}
    let all=engine.elements(forName:"matrix_profile")
    for (i,name) in p.names.enumerated() {
        let group=all.filter{attr($0,"name")==name}
        guard group.count==1 else {throw Warning(name+(group.isEmpty ? " · нет в файле настроек." : " · повтор в файле настроек."))}
        try checkMatrix(group[0],p,i,name)
    }
}
private func checkImport(_ root:XMLElement?, _ p:Receipt) throws {
    try validateImport(root,p)
    let list:XMLElement
    do {list=try api(.list)} catch {throw Warning("HQPlayer не вернул список профилей по API.")}
    let names = (list.children ?? []).compactMap { node -> String? in
        guard let item = node as? XMLElement else {return nil}
        return attr(item,"name") ?? attr(item,"value")
    }
    for name in p.names where names.filter({$0==name}).count != 1 {
        throw Warning(name+" · по API профиль отсутствует или повторяется.")
    }
}
private func stopped(_ report: inout [String:Any]) throws -> String {
    func read(_ query:Query) throws -> [String:String] {
        do {return try fields(api(query))}
        catch {throw Warning("Нет ответа HQPlayer на "+query.rawValue+". Проверьте плеер.")}
    }
    let profile = try read(.profile)
    let state = try read(.state)
    let status = try read(.status)
    report["MatrixGetProfile"] = profile
    report["Status"] = status
    report["State"] = state
    guard status["state"] == "0", state["state"] == "0" else {
        throw Warning("Остановите HQPlayer между свипами и повторите проверку.")
    }
    guard state["convolution"] == "0" else {throw Warning("Проверьте отдельную Convolution.")}
    guard let name=profile["value"],let other=state["matrix_profile"] else {
        throw Warning("Не получены оба поля профиля из MatrixGetProfile и State.")
    }
    guard name==other else {
        throw Warning("Профили MatrixGetProfile и State не совпали. Свип не запускайте.")
    }
    return name
}

// A controlled restart is a separate, user-confirmed transaction. Never pass an
// arbitrary path, XML setting, executable or profile name through this interface.
private let fm = FileManager.default
private let settingsDir = home.appendingPathComponent(".hqplayer")
private let settingsFile = settingsDir.appendingPathComponent("settings.xml")
private let recovery = settingsDir.appendingPathComponent("PhaseForge-recovery.json")
private let maxSettings = 10*1024*1024
private func digest(_ d:Data) -> String { SHA256.hash(data:d).map{String(format:"%02x",$0)}.joined() }
private struct Backup: Codable {
    let sha:String
    let installed:String
    let folder:String
    let matrix:String
    var url:URL { settingsDir.appendingPathComponent("PhaseForge-"+sha+".xml") }
}
private func recoveryInfo() throws -> Backup? {
    guard fm.fileExists(atPath:recovery.path) else{return nil}
    guard let data=readFile(recovery,max:32768), let b=try? JSONDecoder().decode(Backup.self,from:data),
          b.sha.range(of:"^[a-f0-9]{64}$",options:.regularExpression) != nil,
          let original=readFile(b.url,max:maxSettings), digest(original)==b.sha
    else{throw Warning("Резервная копия повреждена. Проверьте папку .hqplayer на Mac.")}
    return b
}
private func showBackup(_ report:inout [String:Any]) {
    report.removeValue(forKey:"backup")
    do {
        if let b=try recoveryInfo(){
            report["backup"]=["sha":b.sha,"folder":b.folder,"path":b.url.path,"matrix":b.matrix]
        }
    } catch { report["problem"]="Проверьте резервную копию в .hqplayer. Изменения запрещены." }
}
private func localBytes() throws -> Data {
    guard settingsDir.resolvingSymlinksInPath().path == home.resolvingSymlinksInPath().appendingPathComponent(".hqplayer").path,
          let d=readFile(settingsFile,max:maxSettings) else {throw Warning("Настройки Desktop 5 недоступны.")}
    return d
}
private func requireIdle(_ report:inout [String:Any]) throws {
    _ = try stopped(&report)
    guard let s=report["Status"] as? [String:String], s["tracks_total"]=="0",s["queued"]=="0",try playlist().isEmpty
    else {throw Warning("Остановите HQPlayer и очистите очередь перед перезапуском.")}
}
private func merged(_ original:Data,_ p:Receipt) throws -> Data {
    let error=Warning("Нужны одинаковое число выходов, отключённая Convolution и новые имена профилей.")
    guard let input=readFile(URL(fileURLWithPath:p.folder).appendingPathComponent("settings-with-profiles.xml"),max:maxSettings),
          digest(input)==p.hashes["settings-with-profiles.xml"],let source=try parse(input),
          let sourceEngine=source.elements(forName:"engine").first,
          let root=try parse(original),root.name=="hqplayer",root.elements(forName:"engine").count==1,
          let e=root.elements(forName:"engine").first,attr(e,"channels")==String(p.outputs),
          e.elements(forName:"matrix").count==1,let m=e.elements(forName:"matrix").first,
          e.elements(forName:"convolution").allSatisfy({attr($0,"enabled")=="0" || (($0.attributes ?? []).isEmpty && $0.childCount==0)}),
          !e.elements(forName:"matrix_profile").contains(where:{p.names.contains(attr($0,"name") ?? "")})
    else {throw error}
    try validateImport(source,p)
    // Copy only allowlisted generated nodes. The source export may be from
    // a different system and must not overwrite the device, volume or library.
    let profiles=sourceEngine.elements(forName:"matrix_profile")
    for (idx,name) in p.names.enumerated() {
        guard let node=profiles.first(where:{attr($0,"name")==name}),
              node.elements(forName:"pipeline").count==128,
              (node.attributes ?? []).allSatisfy({["name","engine","expand_hf","iir2fir"].contains($0.name ?? "")}),
              (node.children ?? []).allSatisfy({$0.kind == .text ? ($0.stringValue ?? "").trimmingCharacters(in:.whitespacesAndNewlines).isEmpty : $0.kind == .element && ["pipeline","post_process"].contains($0.name ?? "")})
        else { throw error }
        if idx==0 {
            let mute=node.copy() as! XMLElement
            mute.name="matrix"
            mute.addAttribute(XMLNode.attribute(withName:"enabled",stringValue:"1") as! XMLNode)
            e.replaceChild(at:m.index,with:mute)
        }
        e.addChild(node.copy() as! XMLElement)
    }
    let result=Data(("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"+root.xmlString(options:.nodeCompactEmptyElement)+"\n").utf8)
    guard result.count<=maxSettings else {throw error}
    try validateImport(try parse(result),p)
    return result
}
#if FF_AGENT_FIXTURE
private func closeDesktop() throws { }
private func openDesktop() throws { }
#else
private let appPath = URL(fileURLWithPath:"/Applications/HQPlayer5Desktop.app")
private func desktops() -> [NSRunningApplication] {
    NSRunningApplication.runningApplications(withBundleIdentifier:"com.signalyst.HQPlayer5Desktop")
}
private func closeDesktop() throws {
    let apps=desktops()
    guard apps.count==1, let app=apps.first,app.bundleURL?.path==appPath.path,
          app.executableURL?.path==appPath.path+"/Contents/MacOS/HQPlayer5Desktop",
          app.terminate() else {throw Warning("Не удалось штатно закрыть HQPlayer5Desktop в /Applications. Настройки не заменены.")}
    let end=ProcessInfo.processInfo.systemUptime+10
    while !app.isTerminated && ProcessInfo.processInfo.systemUptime<end {
        RunLoop.current.run(until:Date(timeIntervalSinceNow:0.1))
    }
    guard app.isTerminated,desktops().isEmpty,(try? api(.status)) == nil else {
        throw Warning("Ожидается закрытие HQPlayer. Настройки не заменены.")
    }
}
private func openDesktop() throws {
    guard desktops().isEmpty else {throw Warning("Плеер уже запущен. Проверьте состояние.")}
    let cfg=NSWorkspace.OpenConfiguration()
    cfg.activates=false
    cfg.addsToRecentItems=false
    var opened=false
    NSWorkspace.shared.openApplication(at:appPath,configuration:cfg){ app,_ in opened=app?.bundleURL?.path==appPath.path }
    let end=ProcessInfo.processInfo.systemUptime+15
    while ProcessInfo.processInfo.systemUptime<end {
        RunLoop.current.run(until:Date(timeIntervalSinceNow:0.2))
        if opened,desktops().count==1,(try? api(.status)) != nil{return}
    }
    throw Warning("Запуск Desktop 5 не подтверждён. Проверьте плеер и резервную копию. Не запускайте свип.")
}
#endif
private func restart(_ before:Data,_ replacement:Data,_ backup:Backup,_ restoring:Bool,_ report:inout [String:Any]) throws {
    try requireIdle(&report)
    guard try localBytes()==before else {throw Warning("Настройки изменились. Повторите проверку.")}
    if !restoring {
        if !fm.fileExists(atPath:backup.url.path) {try before.write(to:backup.url,options:.withoutOverwriting)}
        guard readFile(backup.url,max:maxSettings)==before else {throw Warning("Не удалось подтвердить копию настроек.")}
    }
    do {try closeDesktop()} catch {
        report["refreshRequired"]=true
        throw Warning("Не подтверждено закрытие HQPlayer. Настройки не заменены. Проверьте, закрыто ли окно Matrix Pipeline, затем нажмите «Обновить».")
    }
    do {
        guard try localBytes()==before else {
            report["refreshRequired"]=true
            throw Warning("При закрытии HQPlayer изменил настройки. Агент не заменял XML. Проверьте плеер и нажмите «Обновить».")
        }
        if !restoring {try JSONEncoder().encode(backup).write(to:recovery,options:.withoutOverwriting)}
        try replacement.write(to:settingsFile,options:.atomic)
        guard try localBytes()==replacement else {throw Warning("Запись не подтверждена. Проверьте резервную копию.")}
    } catch {
        if (try? localBytes())==before {
            if !restoring, (try? recoveryInfo())?.sha==backup.sha {try? fm.removeItem(at:recovery)}
            try openDesktop()
        }
        throw error
    }
    do {try openDesktop()} catch {
        report["refreshRequired"]=true
        throw Warning("XML уже записан. Запуск HQPlayer не подтверждён. Проверьте плеер и нажмите «Обновить».")
    }
    try requireIdle(&report)
    report["saved"]=settings(configuration())
}
// Only the generated startup matrix may have been re-serialized.
// Reconstruct the installed image from two independently checked inputs.
// Normalization never applies to device, volume, library or saved profiles.
private func compareInstall(_ b:Backup,_ p:Receipt?,_ original:Data,_ now:Data,
                            _ report:inout [String:Any]) throws {
    let actual=digest(now)
    var result:[String:Any]=["backupSha":b.sha,"backupMatches":digest(original)==b.sha,
        "installedSha":b.installed,"currentSha":actual,"identical":actual==b.installed,
        "original":actual==b.sha,"equivalent":false]
    defer {report["comparison"]=result}
    guard digest(original)==b.sha else {throw Warning("Изменилась резервная копия.")}
    guard b.installed != b.sha,p==nil || p?.folder==b.folder else {throw Warning("Пакет отличается от записи восстановления.")}
    if actual==b.installed {result["equivalent"]=true;return}
    if actual==b.sha {return}
    guard let p=p,p.folder==b.folder else {throw Warning("Для сверки изменённого XML нужен исходный пакет.")}
    try verify(p)
    let expected=try merged(original,p)
    result["reconstructedMatches"]=digest(expected)==b.installed
    guard digest(expected)==b.installed,let left=try parse(expected),let right=try parse(now),
          let old=left.elements(forName:"engine").first?.elements(forName:"matrix").first,
          let live=right.elements(forName:"engine").first?.elements(forName:"matrix").first
    else {throw Warning("Не подтверждён установленный образ XML.")}
    let lines=live.elements(forName:"pipeline")
    let seen=Set(lines.compactMap {Int(attr($0,"channel") ?? "")})
    result["outputs"]=p.outputs
    result["before"]=old.elements(forName:"pipeline").count
    result["after"]=lines.count
    result["missingPhysical"]=(0..<p.outputs).filter{!seen.contains($0)}.map{$0+1}
    result["missingUnused"]=(p.outputs..<128).filter{!seen.contains($0)}.map{$0+1}
    result["plugins"]=live.elements(forName:"post_process").flatMap{$0.elements(forName:"plugin")}.map{
        ["type":String((attr($0,"type") ?? "?").prefix(40)),"enabled":attr($0,"enabled")=="0" ? "0":"unknown-or-on"]
    }
    result["rows"]=lines.prefix(128).map{ line -> [String:String] in
        var row=["unit":"dB","expectedGain":"-200"]
        for key in ["channel","mixdown","gain","source"] {row[key]=String((attr(line,key) ?? "").prefix(24))}
        return row
    }
    guard lines.count==p.outputs || lines.count==128 else {throw Warning("Неполное число резервных строк matrix.")}
    try validateImport(right,p)
    func attrs(_ node:XMLElement)->[String] {(node.attributes ?? []).map{$0.xmlString}.sorted()}
    guard attrs(old)==attrs(live),(old.namespaces ?? []).isEmpty,(live.namespaces ?? []).isEmpty else {throw Warning("Изменены атрибуты matrix.")}
    old.detach()
    live.detach()
    func equivalent(_ a:XMLNode,_ b:XMLNode)->Bool {
        guard a.kind==b.kind else {return false}
        guard let x=a as? XMLElement,let y=b as? XMLElement else {return a.xmlString.utf8.elementsEqual(b.xmlString.utf8)}
        guard x.name==y.name,x.uri==y.uri,attrs(x).map({Array($0.utf8)})==attrs(y).map({Array($0.utf8)}),
              (x.namespaces ?? []).map({$0.xmlString})==(y.namespaces ?? []).map({$0.xmlString}),
              x.childCount==y.childCount else {return false}
        return zip(x.children ?? [],y.children ?? []).allSatisfy{equivalent($0,$1)}
    }
    let rest=equivalent(left,right)
    result["otherSettingsMatch"]=rest
    guard rest else {throw Warning("Отличия вне engine/matrix. Возврат заблокирован.")}
    result["equivalent"]=true
}
private func restore(_ sha:String,_ receipt:Receipt?,_ report:inout [String:Any]) throws {
    guard let b=try recoveryInfo(), b.sha==sha,let original=readFile(b.url,max:maxSettings),digest(original)==sha
    else{throw Warning("Не найдена проверенная копия.")}
    let now=try localBytes()
    try compareInstall(b,receipt,original,now,&report)
    if digest(now) != sha {
        if digest(now) != b.installed {
            guard let p=receipt,try stopped(&report)==p.names[0] else {throw Warning("Сначала подтвердите MUTE.")}
            try checkImport(configuration(),p)
        }
        try restart(now,original,b,true,&report)
    } else {try requireIdle(&report)}
    guard try localBytes()==original else {throw Warning("Возврат настроек не подтверждён.")}
    try fm.removeItem(at:recovery)
    report["restored"]=true
}

// PlaylistGet is authoritative even when the idle transport reports zero tracks.
// Never echo URIs. Only a local regular WAV in this home can be a recognised item.
private func confined(_ u:URL)->Bool {
    guard u.path.hasPrefix(home.path+"/") else {return false}
    let canonical=home.resolvingSymlinksInPath().appendingPathComponent(String(u.path.dropFirst(home.path.count+1)))
    return u.resolvingSymlinksInPath().path==canonical.path
}
private struct Track: Equatable {
    let index:Int, uri:String, rate:Int?
    var file:URL? {
        let u:URL
        if uri.hasPrefix("/") { u=URL(fileURLWithPath:uri) }
        else {
            guard let v=URL(string:uri),v.isFileURL,(v.host ?? "").isEmpty,v.query==nil,v.fragment==nil else {return nil}
            u=v
        }
        let path=u
        guard path.pathExtension.lowercased()=="wav",path.path.hasPrefix(home.path+"/"),
              confined(path) else {return nil}
        return path
    }
    var label:String {String((file?.lastPathComponent ?? "Другая запись").prefix(80))}
}
private func playlist() throws -> [Track] {
    let root=try api(.playlist)
    guard (attr(root,"result") ?? "OK")=="OK",attr(root,"uri")==nil,attr(root,"path")==nil else {throw Failure.xml}
    var items=[Track](), seen=Set<Int>()
    for node in root.children ?? [] {
        if node.kind == .text && (node.stringValue ?? "").trimmingCharacters(in:.whitespacesAndNewlines).isEmpty {continue}
        guard let e=node as? XMLElement, e.name=="PlaylistItem", let index=Int(attr(e,"index") ?? ""),
              index>0,seen.insert(index).inserted,let uri=attr(e,"uri"),!uri.isEmpty,
              uri.count<4096,attr(e,"path")==nil,uri.rangeOfCharacter(from:.controlCharacters)==nil,
              items.count<32 else {throw Warning("Не удалось проверить позиции PlaylistGet или их больше 32. Сверьте список вручную.")}
        let rate=attr(e,"rate").flatMap(Int.init)
        if attr(e,"rate") != nil && rate==nil {throw Failure.xml}
        items.append(Track(index:index,uri:uri,rate:rate))
    }
    return items
}
private func describe(_ items:[Track],_ report:inout [String:Any]) {
    report["playlist"]=items.map{ t -> [String:Any] in
        var row:[String:Any]=["index":t.index,"name":t.label]
        row["rateHz"]=t.rate
        return row
    }
    report["playlistAt"]=ISO8601DateFormatter().string(from:Date())
}
private func wav(_ u:URL, _ rate:Int) -> String? {
    guard confined(u),
          let data=readFile(u,max:256*1024*1024),data.count>=44,
          data.prefix(4)==Data("RIFF".utf8),data[8..<12]==Data("WAVE".utf8) else {return nil}
    func le(_ start:Int,_ size:Int)->Int {
        (0..<size).reduce(0){ $0 | (Int(data[start+$1]) << (8*$1)) }
    }
    var off=12, stereo=false
    while off+8<=data.count {
        let n=le(off+4,4), tag=data[off..<off+4]
        off+=8
        guard off+n<=data.count else {return nil}
        if tag==Data("fmt ".utf8) {
            guard n>=16,le(off+2,2)==2,le(off+4,4)==rate else {return nil}
            stereo=true
        }
        if tag==Data("data".utf8) && n>0 && stereo {return digest(data)}
        off+=n+n%2
    }
    return nil
}
private func prepareQueue(_ req:Request,_ p:Receipt,_ hash:String,_ profile:String,_ report:inout [String:Any]) throws {
    guard hash.range(of:"^[a-f0-9]{64}$",options:.regularExpression) != nil,
          p.sweepSha==nil || p.sweepSha==hash,let hz=req.sweepRate,hz>0,req.sweepChannel==p.sweep else {
        throw Warning("WAV, частота или каналы не совпали с пакетом.")
    }
    let file=URL(fileURLWithPath:p.folder).deletingLastPathComponent().deletingLastPathComponent()
        .appendingPathComponent("plan/hqplayer/sweep-"+hash+".wav")
    let sync=Warning("Копия проекта на Mac не совпала по SHA-256, частоте или каналам. Дождитесь синхронизации WAV.")
    guard wav(file,hz)==hash else {throw sync}
    let changed=Warning("Плейлист, профиль или громкость изменились. Запросите новый просмотр.")
    func volume(_ r:[String:Any]) throws -> Double {
        guard let s=r["Status"] as? [String:String],s["queued"]=="0",s["repeat"]=="0",s["random"]=="0"
        else {throw Warning("Отключите повтор и перемешивание, проверьте отложенную очередь.")}
        guard let v=Double((r["State"] as? [String:String])?["volume"] ?? ""),v.isFinite,
              s["volume"]==nil || Double(s["volume"]!)==v else {throw Warning("Общая громкость не подтверждена.")}
        return v
    }
    let level=try volume(report)
    func check(_ r:inout [String:Any]) throws {
        guard try stopped(&r)==profile,try volume(r)==level else {throw changed}
    }
    var rows=try playlist()
    describe(rows,&report)
    func identify(_ row:Track) -> String? {
        guard let u=row.file, row.rate==nil || row.rate==hz, wav(u,hz)==hash else {return nil}
        return hash
    }
    var keep=false, remove=[Track]()
    for t in rows {
        guard let kind=identify(t) else {throw Warning("Позиция \(t.index) · \(t.label) не совпала с проверенным WAV. Записи сохранены.")}
        if kind==hash && !keep {keep=true} else {remove.append(t)}
    }
    try check(&report)
    if !remove.isEmpty || !keep {
        guard profile==p.names[0] else {throw Warning("Для изменения плейлиста сначала подтвердите MUTE.")}
        let signature:[Any]=[p.folder,profile,level,hash,hz,rows.map{[$0.index,$0.uri,$0.rate ?? 0] as [Any]}]
        let token=digest(try JSONSerialization.data(withJSONObject:signature))
        guard let commit=req.queueCommit else {
            report["queuePlan"]=["token":token,"remove":remove.map{$0.index},"add":!keep] as [String:Any]
            return
        }
        guard commit==token else {throw changed}
        try verify(p)
        try checkImport(configuration(),p)
        func mutate(_ command:Query,_ argument:String,_ expected:[String],_ r:inout [String:Any]) throws {
            try check(&r)
            let observed=try playlist()
            describe(observed,&r)
            guard observed==rows else {throw changed}
            var acknowledged=false
            do {let reply=try api(command,argument); acknowledged=attr(reply,"result")=="OK"} catch {}
            r.removeValue(forKey:"playlist")
            let actual=try playlist()
            describe(actual,&r)
            try check(&r)
            guard acknowledged else {throw Warning("Нет подтверждения записи. Список перечитан. Сверьте его без повтора команды.")}
            guard actual.map({$0.uri})==expected || (command == .add && actual.count==1 && identify(actual[0])==hash)
                else {throw changed}
            rows=actual
        }
        for item in remove.reversed() {
            guard let at=rows.lastIndex(where:{$0.uri==item.uri}),identify(rows[at]) != nil else {throw changed}
            var expected=rows
            let target=expected.remove(at:at)
            try mutate(.remove,String(target.index),expected.map{$0.uri},&report)
        }
        if !keep {
            guard rows.isEmpty,wav(file,hz)==hash else {throw sync}
            try mutate(.add,file.path,[file.path],&report)
        }
    }
    let final=try playlist()
    describe(final,&report)
    guard final==rows,final.count==1,identify(final[0])==hash,wav(file,hz)==hash else {throw changed}
    try check(&report)
    report["sweepHash"]=hash
}

// Only read records inside a playback interval. Configuration dumps after stop
// and NAA capabilities are not evidence of the format sent to the DAC.
private func lastPlayback() -> [String:Any]? {
    let url=settingsDir.appendingPathComponent("HQPlayer5Desktop.log")
    guard confined(url),
          (try? url.resourceValues(forKeys:[.isRegularFileKey]).isRegularFile)==true,
          let f=try? FileHandle(forReadingFrom:url) else {return nil}
    defer {try? f.close()}
    guard let size=try? f.seekToEnd(),(try? f.seek(toOffset:size>2097152 ? size-2097152 : 0)) != nil,
          let data=try? f.read(upToCount:2097152) else {return nil}
    let lines=String(decoding:data,as:UTF8.self).components(separatedBy:"\n")
    guard let start=lines.lastIndex(where:{$0.contains(" Play (")}) else {return nil}
    func time(_ line:String)->String {String(line.dropFirst(2).prefix(19))}
    func groups(_ line:String,_ pattern:String)->[String]? {
        guard let re=try? NSRegularExpression(pattern:pattern),
              let match=re.firstMatch(in:line,range:NSRange(line.startIndex...,in:line)) else {return nil}
        return (1..<match.numberOfRanges).map{(line as NSString).substring(with:match.range(at:$0))}
    }
    var info:[String:Any]=["source":"HQPlayer5Desktop.log","startedLocal":time(lines[start]),"historical":true]
    var gains=[String:Double](),filters=[String:String]()
    for line in lines[start...] {
        if line.contains("Playback engine stopped") {info["stoppedLocal"]=time(line);break}
        if !line.contains("Matrix pipeline") && !line.contains("Convolution filter from") && !line.contains("NAA output network format:") && !line.contains("Set volume:") {continue}
        if let g=groups(line,#"Matrix pipeline (\d+): \d+ -> \d+ ([-.0-9]+)/"#),
           let i=Int(g[0]),(0..<128).contains(i),let v=Double(g[1]),v.isFinite {gains[String(i+1)]=v}
        if let g=groups(line,#"/(PF-[0-9-]+)/protection/([0-9]+\.wav|ref\.wav)" for channel (\d+)"#),
           let i=Int(g[2]),(0..<128).contains(i) {filters[String(i+1)]=g[0]+"/"+g[1]}
        if let g=groups(line,#"NAA output network format: (\d+)/(\d+)/(\d+) \[(\w+)\]"#),
           let rate=Int(g[0]),let bits=Int(g[1]),let count=Int(g[2]) {
            info["format"]=["rateHz":rate,"bits":bits,"channels":count,"encoding":g[3]] as [String:Any]
        }
        if let g=groups(line,#"Set volume: ([-.0-9]+)"#),let v=Double(g[0]),v.isFinite {info["volumeDb"]=v}
    }
    info["gainsDb"]=gains
    info["filters"]=filters
    return info
}

private func master(_ report:[String:Any]) throws -> Double {
    guard let s=report["State"] as? [String:String],let t=report["Status"] as? [String:String],
          let db=Double(s["volume"] ?? ""),db.isFinite,Double(t["volume"] ?? "")==db
    else {throw Warning("Показания общей громкости не согласованы.")}
    return db
}
private func control(_ req:Request,_ action:String,_ report:inout [String:Any]) throws {
    guard let p=req.receipt,req.select==nil,req.apply==nil,req.restore==nil,req.queueCommit==nil else {throw Failure.xml}
    if action=="stop" {
        guard attr(try api(.stop),"result")=="OK" else {throw Warning("Нет ответа Stop. Сверьте плеер.")}
        _=try stopped(&report)
        report["transport"]="stopped"
        return
    }
    try verify(p)
    try checkImport(configuration(),p)
    let name=try stopped(&report)
    guard req.previous==name,let expected=req.expectedLevel,try master(report)==expected else {throw Warning("Изменился профиль или громкость.")}
    if action=="volume" {
        guard name==p.names[0],req.sweepHash==nil,let target=req.level,(-100 ... -1).contains(target),target.isFinite else {throw Failure.xml}
        guard attr(try api(.volume,String(target)),"result")=="OK",
              try stopped(&report)==name,try master(report)==target else {throw Warning("Уровень не подтверждён. Проверьте Mac без повтора записи.")}
        report["transport"]="level"
    } else if action=="sweep" {
        guard let hash=req.sweepHash,req.level==nil,expected<0,p.names.dropFirst().contains(name),
              p.sweepSha==hash else {throw Failure.xml}
        try prepareQueue(req,p,hash,name,&report)
        guard report["sweepHash"] as? String==hash,try stopped(&report)==name,
              try master(report)==expected else {throw Warning("Не подтверждены WAV, профиль или уровень.")}
        guard attr(try api(.play),"result")=="OK" else {throw Warning("Нет подтверждения Play. Сверьте плеер, не повторяйте запуск.")}
        report["transport"]="playAcknowledged"
        for k in ["Status","State","MatrixGetProfile"] {report.removeValue(forKey:k)}
    } else {throw Failure.xml}
}
private func operate(_ req:Request, _ report:inout [String:Any]) throws {
    if let action=req.action {try control(req,action,&report); return}
    guard req.queueCommit==nil || req.sweepHash != nil, req.restore==nil || req.sweepHash==nil else {throw Failure.xml}
    if let sha=req.restore {
        guard req.select==nil,req.apply==nil else {throw Failure.xml}
        try restore(sha,req.receipt,&report)
        return
    }
    guard let p=req.receipt else {throw Failure.xml}
    guard req.sweepHash==nil || (req.select==nil && req.apply==nil) else {throw Failure.xml}
    if req.select==nil && req.apply==nil && req.sweepHash==nil,let b=try recoveryInfo(),
       let original=readFile(b.url,max:maxSettings) {
        do {try compareInstall(b,p,original,try localBytes(),&report)}
        catch {report["comparisonIssue"]=(error as? Warning)?.message ?? "Не удалось сравнить XML."}
    }
    try verify(p)
    report["folder"] = p.folder
    report["synced"] = true
    let root = configuration()
    if let saved = settings(root){report["saved"] = saved}
    var selection=req.select
    if let hash=req.apply {
        guard selection==nil,try recoveryInfo()==nil else {throw Warning("Сначала верните сохранённые настройки.")}
        let before=try localBytes()
        guard hash==digest(before) else {throw Warning("Настройки изменились. Проверьте пакет повторно.")}
        let next=try merged(before,p)
        let backup=Backup(sha:hash,installed:digest(next),folder:p.folder,matrix:(settings(root)?["matrix"] as? String) ?? "")
        try restart(before,next,backup,false,&report)
        try verify(p)
        try checkImport(configuration(),p)
        selection=0
    } else {
        do {try checkImport(root,p)}
        catch {
            // A partially installed or invalid package must not look like a new installation.
            let existing=root?.elements(forName:"engine").first?.elements(forName:"matrix_profile") ?? []
            guard req.select==nil,req.sweepHash==nil,try recoveryInfo()==nil,
                  !existing.contains(where:{p.names.contains(attr($0,"name") ?? "")}) else {throw error}
            let before=try localBytes()
            _=try merged(before,p)
            try requireIdle(&report)
            report["canApply"]=digest(before)
            return
        }
    }
    report["loaded"]=true
    var current = try stopped(&report)
    // Closing Matrix Pipeline can clear both live names. Only a separate
    // MUTE command may recover. A check or band request never writes here.
    if current.isEmpty && selection != 0 {
        report["canMute"]=true
        return
    }
    guard current.isEmpty || p.names.contains(current) || selection==0 else {
        throw Warning("Активный профиль не входит в проверенный пакет. Сверьте Matrix Pipeline.")
    }
    if let i = selection {
        guard p.names.indices.contains(i), i == 0 || (req.previous == current && p.names.contains(current)) else {
            throw Warning("Изменился активный профиль. Проверьте пакет и выберите MUTE.")
        }
        // Only a generated, validated name enters this command. Never retry a write.
        let response:XMLElement
        do {response=try api(.select,p.names[i])}
        catch {throw Warning("Нет ответа на выбор "+p.names[i]+". Проверьте пакет. Свип не запускайте.")}
        guard attr(response,"result")=="OK" else {
            throw Warning("HQPlayer отклонил выбор "+p.names[i]+".")
        }
        current = try stopped(&report)
        guard current == p.names[i] else {
            throw Warning("Не подтверждён профиль "+p.names[i]+". Свип не запускайте.")
        }
    }
    if let hash=req.sweepHash {
        do {try prepareQueue(req,p,hash,current,&report)}
        catch {
            report.removeValue(forKey:"sweepHash")
            report.removeValue(forKey:"queuePlan")
            report["queueProblem"]=(error as? Warning)?.message ?? "Не удалось проверить плейлист. Повторите чтение без записи."
            // Preserve a separately re-checked MUTE path on a playlist failure.
            guard try stopped(&report)==current else {throw Warning("Профиль изменился. Проверьте пакет.")}
        }
    }
    guard p.names.contains(current) else {throw Warning("Не подтверждено имя профиля пакета.")}
    report["verified"] = true
    report["active"] = current
}

signal(SIGPIPE,SIG_IGN)
umask(0o077)
private var report:[String:Any] = ["schema":1, "build":"b173", "home":home.path]
private let request = FileHandle.standardInput.readDataToEndOfFile()
private func configuration() -> XMLElement? {
    readFile(home.appendingPathComponent(".hqplayer/settings.xml"),max:10*1024*1024).flatMap{try? parse($0)}
}
if request.isEmpty {
    if let saved = settings(configuration()){report["saved"] = saved}
    for query in [Query.info,.status,.state,.profile] {
        do { report[query.rawValue] = try fields(api(query)) }
        catch { if query == .status {break} }
    }
} else {
    do {
        guard request.count <= 32768 else {throw Failure.xml}
        let req = try JSONDecoder().decode(Request.self,from:request)
        let fd=open(settingsDir.path,O_RDONLY | O_DIRECTORY | O_NOFOLLOW)
        guard fd>=0 else {throw Warning("Нет доступа к папке .hqplayer.")}
        defer {close(fd)}
        guard flock(fd,LOCK_EX | LOCK_NB)==0 else {throw Warning("Другой запрос к агенту ещё выполняется.")}
        try operate(req,&report)
    } catch let error as Warning {report["problem"] = error.message}
      catch Failure.socket {report["problem"]="Не удалось получить ответ по API HQPlayer. Свип не запускайте."}
      catch Failure.xml {report["problem"]="Ошибка формата XML, команды или данных пакета. Свип не запускайте."}
      catch {report["problem"]="Не удалось выполнить операцию агента. Сверьте настройки и резервную копию."}
}
if report["playlist"] == nil, report["Status"] != nil, let items=try? playlist() {describe(items,&report)}
report["sampledAt"]=ISO8601DateFormatter().string(from:Date())
report["lastPlayback"]=lastPlayback()
showBackup(&report)
if let bytes = try? JSONSerialization.data(withJSONObject:report,options:[.sortedKeys]) {
    FileHandle.standardOutput.write(bytes)
    print("")
} else {exit(1)}
