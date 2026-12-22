"""Run against the Rust STUDIO_MATRIX_FIXTURE agent fixture. Uses only a temporary
home and an ephemeral loopback port. Never installs the helper or opens HQPlayer."""
import hashlib
import struct
import json
from pathlib import Path
import socketserver
import subprocess
import sys
import tempfile
import threading
import xml.etree.ElementTree as ET


transports=[]
status_volume="-37"
class Player(socketserver.StreamRequestHandler):
    def handle(self):
        global current, lost, flip, volume, state, status_volume
        msg = ET.fromstring(self.rfile.readline(4096))
        reply = ET.Element(msg.tag)
        if msg.tag == "MatrixListProfiles":
            for name in names:
                ET.SubElement(reply, "Profile", name=name)
        elif msg.tag == "MatrixGetProfile":
            reply.set("value", current)
        elif msg.tag == "Status":
            reply.attrib.update(state=state, tracks_total=tracks, queued="0",repeat=repeat,random=random,volume=status_volume)
        elif msg.tag=="PlaylistGet":
            assert msg.get("picture")=="0"
            for i,uri in enumerate(queue,1):
                ET.SubElement(reply,"PlaylistItem",index=str(i),uri=uri,rate="176400")
            if flip:
                queue.reverse()
                flip=False
        elif msg.tag in ("PlaylistAdd","PlaylistRemove"):
            assert current==names[0] and state=="0" and repeat==random=="0"
            writes.append(msg.tag)
            if msg.tag=="PlaylistAdd":
                assert all(msg.get(k)=="0" for k in ("start","queued","freewheel","clear"))
                queue.append(msg.get("uri"))
            else:
                queue.pop(int(msg.get("index"))-1)
            if lost:
                lost=False
                return
            reply.set("result","OK")
        elif msg.tag in ("Play","Stop","Volume"):
            transports.append(msg.tag)
            if msg.tag=="Volume":
                volume=status_volume=msg.get("value")
            else: state="1" if msg.tag=="Play" else "0"
            reply.set("result","OK")
        elif msg.tag == "State":
            reply.attrib.update(state=state, convolution=convolution,volume=volume,
                                matrix_profile="other" if disagree else current)
        elif msg.tag == "MatrixSetProfile":
            assert state == "0" and msg.attrib["value"] in names
            calls.append(msg.attrib["value"])
            if not stale:
                current = calls[-1]
            reply.set("result", "OK")
        else:
            raise AssertionError(msg.tag)
        self.wfile.write(ET.tostring(reply) + b"\n")


def run(index=None, previous=None, ok=False, writes=0):
    req = dict(receipt=receipt, select=index, previous=previous)
    count = len(calls)
    response = json.loads(subprocess.check_output([str(binary)], input=json.dumps(req).encode(), timeout=10))
    assert bool(response.get("verified")) == ok, response
    assert len(calls) == count + writes
    if ok:
        assert response["active"] == current
    else:
        assert response["problem"]
    return response


with tempfile.TemporaryDirectory() as tmp, socketserver.TCPServer(("127.0.0.1", 0), Player) as server:
    base = Path(tmp).resolve()
    source = (Path(__file__).resolve().parents[1] / "src/HqpAgent.swift").read_text()
    assert "UInt16(4321)" in source and "FileManager.default.homeDirectoryForCurrentUser" in source
    # Simulate a launch failure after settings have already been written.
    source=source.replace("private func openDesktop() throws { }",
                          'private func openDesktop() throws { if fm.fileExists(atPath:home.appendingPathComponent("no-launch").path) {throw Failure.socket} }')
    assert 'appendingPathComponent("no-launch")' in source
    tone=b"synthetic test fixture"
    script = base / "helper.swift"
    script.write_text(source.replace("UInt16(4321)",f"UInt16({server.server_address[1]})")
                      .replace("FileManager.default.homeDirectoryForCurrentUser",f'URL(fileURLWithPath:"{base}")'))
    assert "4321" not in script.read_text()
    binary = base / "helper"
    subprocess.run(["swiftc","-D","FF_AGENT_FIXTURE","-module-cache-path",str(Path(__file__).parent.parent/"target"/"agent-test-cache"),str(script),"-o",str(binary)],check=True)
    fixture = Path(sys.argv[1])
    receipt = json.loads((fixture/"fixture.json").read_bytes())
    assert receipt["folder"].startswith("/Users/player/Library/CloudStorage/GoogleDrive-test/")
    folder = base / receipt["folder"].removeprefix("/Users/player/")
    assert folder.resolve().is_relative_to(base)
    receipt["folder"] = str(folder)
    (folder/"protection").mkdir(parents=True)
    for file,digest in receipt["hashes"].items():
        assert (folder/file).resolve().is_relative_to(folder)
        data = (fixture/file).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest
        if file.endswith(".xml"):
            data = data.replace(b"/Users/player/",str(base).encode()+b"/")
            receipt["hashes"][file]=hashlib.sha256(data).hexdigest()
        (folder/file).write_bytes(data)
    settings = base/".hqplayer/settings.xml"
    settings.parent.mkdir()
    xml = (folder/"settings-with-profiles.xml").read_bytes()
    names = receipt["names"]
    calls, current, state, convolution, stale, disagree = [], "", "0", "0", False, False
    tracks = "0"
    queue,writes,repeat,random,volume,flip,lost=[],[],"0","0","-37",False,False
    threading.Thread(target=server.serve_forever, daemon=True).start()
    initial = run(); assert initial.get("synced"),initial
    def action(**kwargs):
        payload = dict(receipt=receipt, **kwargs) if "restore" not in kwargs else kwargs
        return json.loads(subprocess.check_output([str(binary)], input=json.dumps(payload).encode(),timeout=12))
    original=b'<hqplayer><engine channels="8"><convolution enabled="0"/><matrix enabled="1" name="before"/><matrix_profile name="other"/><device name="unchanged"/></engine></hqplayer>'
    settings.write_bytes(original)
    check=action()
    assert check["canApply"]==hashlib.sha256(original).hexdigest(),check
    sha=check["canApply"]
    state="2"
    assert action(apply=sha).get("problem")
    state,tracks="0","0"
    tracks="1"
    assert action(apply=sha).get("problem")
    tracks="0"
    queue.append("file:///other.wav")
    assert action(apply=sha).get("problem")
    queue.clear()
    tracks="0"
    assert action(apply="0"*64).get("problem") and settings.read_bytes()==original
    applied=action(apply=sha)
    assert applied.get("verified") and applied["active"]==names[0] and applied["backup"]["sha"]==sha,applied
    test=ET.parse(settings).find("engine")
    assert test.find("device").get("name")=="unchanged"
    assert [e.get("name") for e in test.findall("matrix_profile")]==["other",*names]
    # Independent, fixed expected rows for the 8-channel Rust fixture.
    expected=[("0","01"),("1","01"),("0","01"),("1","01"),("0","02"),("1","02"),("0","ref"),("1","03")]
    active=[set(),set(),{2,4,7},{6,7},{7,8}]
    gain=-23
    if sys.argv[4:]==["--wall-r"]:
        # Second fixed map, with unused DAC outputs 3 and 4.
        expected=[("0","02"),("1","02"),("0",None),("1",None),("0","01"),("1","01"),("0","ref"),("1","03")]
        active=[set(),set(),{6,7},{2,7},{7,8}]
        gain=-20
    assert receipt["wavTiming"]=={"rateHz":176400,"taps":131072,"padding":"end"}
    for name in ["01","02","03","ref"]:
        raw=(folder/"protection"/(name+".wav")).read_bytes()
        assert struct.unpack_from("<HHI",raw,20)==(3,1,176400)
        assert struct.unpack_from("<H",raw,34)==(64,)
        assert struct.unpack_from("<I",raw,40)[0]==len(raw)-44==131072*8
    for node,live in zip([test.find("matrix"),*test.findall("matrix_profile")[1:]], active,strict=True):
        rows=node.findall("pipeline")
        assert len(rows)==128
        for i,(source,key) in enumerate(expected):
            line=rows[i]
            assert int(line.get("channel"))==int(line.get("mixdown"))==i
            assert line.get("source")==source
            assert line.get("process").strip('"')==(str(folder/"protection"/(key+".wav")) if key else "")
            assert float(line.get("gain"))==(gain if i+1 in live else -200)
    for kind,val in (("source","2"),("process",""),("gain","-20"),("mixdown","1")):
        for target in ["matrix", "matrix_profile"]:
            bad=ET.fromstring(settings.read_bytes())
            item=bad.find("engine/"+target) if target=="matrix" else bad.findall("engine/matrix_profile")[-1]
            item.find("pipeline").set(kind,val)
            clean=settings.read_bytes()
            settings.write_bytes(ET.tostring(bad))
            before=len(calls)
            refusal=action(select=1,previous=current)
            assert "выход 1" in refusal.get("problem","") and len(calls)==before,refusal
            settings.write_bytes(clean)
    assert action(apply=sha).get("problem")
    assert action(restore="f"*64).get("problem")
    active=settings.read_bytes()
    settings.write_bytes(active+b" ")
    assert action(restore=sha).get("problem") and settings.read_bytes()==active+b" "
    settings.write_bytes(active)
    state="1"
    assert action(restore=sha).get("problem")
    state="0"
    folder.rename(base/"offline")
    restored=action(restore=sha)
    assert restored.get("restored") and "backup" not in restored and settings.read_bytes()==original,restored
    (base/"offline").rename(folder)
    assert action(apply=sha).get("verified")
    doc=ET.fromstring(settings.read_bytes())
    matrix=doc.find("engine/matrix")
    for line in matrix.findall("pipeline")[receipt["outputs"]:]: matrix.remove(line)
    for line in matrix.findall("pipeline"): line.set("gain","-200.00")
    post=matrix.find("post_process")
    if post is None: post=ET.SubElement(matrix,"post_process")
    post.clear()
    for typ in ("bauer","loudness","correction"): ET.SubElement(post,"plugin",type=typ,enabled="0")
    for node,key,val in [(doc,"unrelated","1"),(matrix,"unknown","1"),(post[0],"enabled","1"),(matrix.find("pipeline"),"gain","-199")]:
        before=node.get(key)
        node.set(key,val)
        data=ET.tostring(doc)
        settings.write_bytes(data)
        assert action(restore=sha,receipt=receipt).get("problem") and settings.read_bytes()==data
        if before is None: del node.attrib[key]
        else: node.set(key,before)
    for n in [9,127]:
        variant=ET.fromstring(active)
        section=variant.find("engine/matrix")
        for line in section.findall("pipeline")[n:]: section.remove(line)
        settings.write_bytes(ET.tostring(variant))
        assert action(restore=sha,receipt=receipt).get("problem")
    for key,value in [("xmlns:q","urn:unknown"),("extra","1")]:
        matrix.set(key,value)
        settings.write_bytes(ET.tostring(doc))
        assert action(restore=sha,receipt=receipt).get("problem")
        del matrix.attrib[key]
    other=doc.find("engine/matrix_profile")
    other.attrib=dict(reversed(list(other.attrib.items())))
    settings.write_bytes(ET.tostring(doc))
    check=action()
    assert check["comparison"]["equivalent"] and not check["comparison"]["identical"],check
    assert action(restore=sha,receipt=receipt).get("restored") and settings.read_bytes()==original
    flag=base/"no-launch"
    flag.touch()
    failed=action(apply=sha)
    assert failed.get("refreshRequired") and "уже записан" in failed["problem"]
    assert failed.get("backup") and not failed.get("verified") and settings.read_bytes()!=original
    flag.unlink()
    assert action(restore=sha)["restored"] and settings.read_bytes()==original
    current=""
    settings.write_bytes(xml)
    # HQPlayer can shorten the active matrix, reformat gain and insert
    # inactive processors while clearing BOTH live profile names.
    normalized=ET.fromstring(xml)
    matrix=normalized.find("engine/matrix")
    for line in matrix.findall("pipeline")[8:]:
        matrix.remove(line)
    for line in matrix.findall("pipeline"):
        line.set("gain","-200.00")
    post=matrix.find("post_process")
    if post is None:
        post=ET.SubElement(matrix,"post_process")
    for plugin in ("bauer","loudness","correction"):
        ET.SubElement(post,"plugin",enabled="0",type=plugin,preset="default")
    normalized_xml=ET.tostring(normalized)
    settings.write_bytes(normalized_xml)
    n=len(calls)
    for payload in ({},{"select":1,"previous":names[0]}):
        rep=action(**payload)
        assert rep.get("canMute") and rep.get("loaded") and not rep.get("verified"),rep
        assert len(calls)==n and settings.read_bytes()==normalized_xml
    for mode in ("active","unknown","missing","duplicate","nested"):
        bad=ET.fromstring(normalized_xml)
        block=bad.find("engine/matrix/post_process")
        plugin=block.find("plugin")
        if mode=="active":plugin.set("enabled","1")
        if mode=="unknown":plugin.set("type","other")
        if mode=="missing":del plugin.attrib["enabled"]
        if mode=="duplicate":ET.SubElement(block,"plugin",enabled="0",type="bauer")
        if mode=="nested":ET.SubElement(plugin,"unexpected")
        settings.write_bytes(ET.tostring(bad))
        reply=action(select=0)
        assert reply.get("problem") and not reply.get("canMute") and len(calls)==n,(mode,reply)
    settings.write_bytes(normalized_xml)
    disagree=True
    assert "MatrixGetProfile" in run(0)["problem"]
    disagree=False
    run(0,ok=True,writes=1)
    run(1,current,ok=True,writes=1)
    run(0,current,ok=True,writes=1)
    assert settings.read_bytes()==normalized_xml
    settings.write_bytes(xml)
    import struct
    data=struct.pack("<4sI4s4sIHHIIHH4sI4s",b"RIFF",40,b"WAVE",b"fmt ",16,1,2,176400,705600,4,16,b"data",4,b"abcd")
    if len(sys.argv)>3:  # optional local 176400 Hz reference file, read only
        data=Path(sys.argv[3]).read_bytes()
        print("Sweep fixture:",len(data),"bytes",hashlib.sha256(data).hexdigest())
    sha=hashlib.sha256(data).hexdigest()
    sweep=folder.parent.parent/"plan"/"hqplayer"/("sweep-"+sha+".wav")
    sweep.parent.mkdir(parents=True)
    sweep.write_bytes(data)
    def inspect(**options):
        return action(**dict(dict(sweepHash=sha,sweepRate=176400,sweepChannel=receipt["sweep"]),**options))
    assert inspect(sweepRate=48000).get("queueProblem")
    assert inspect(sweepChannel=1-receipt["sweep"]).get("queueProblem")
    preview=inspect(); assert "queuePlan" in preview,preview
    token=preview["queuePlan"]["token"]
    assert not queue and not writes
    repeat="1"
    assert inspect(queueCommit=token).get("queueProblem") and not writes
    repeat,random="0","1"
    assert inspect(queueCommit=token).get("queueProblem") and not writes
    random="0"
    current=names[1]
    assert inspect(queueCommit=token).get("queueProblem") and not writes
    current=names[0]
    volume="-25"
    assert inspect(queueCommit=token).get("queueProblem") and not writes
    volume="-37"
    lost=True
    assert inspect(queueCommit=token).get("queueProblem") and len(queue)==1
    after=inspect(queueCommit=token)
    assert after.get("sweepHash")==sha and writes==["PlaylistAdd"],(after,queue)
    duplicate=base/"Свип & тест.wav"
    duplicate.write_bytes(data)
    queue[:]=[duplicate.as_uri()]
    assert inspect()["sweepHash"]==sha
    duplicate.write_bytes(data+b"no")
    refused=inspect()
    assert refused.get("queueProblem") and refused.get("verified") and not refused.get("sweepHash")
    duplicate.write_bytes(data)
    queue.append(str(sweep))
    plan=inspect()["queuePlan"]
    assert plan["remove"]==[2] and len(writes)==1
    flip=True
    assert inspect(queueCommit=plan["token"]).get("queueProblem") and len(writes)==1
    token=inspect()["queuePlan"]["token"]
    assert inspect(queueCommit=token)["sweepHash"]==sha and writes[-1]=="PlaylistRemove"
    assert len(queue)==1 and len(writes)==2
    queue.append("https://example.org/music")
    assert inspect().get("queueProblem") and len(writes)==2
    queue.clear()
    assert inspect(queueCommit=inspect()["queuePlan"]["token"])["sweepHash"]==sha
    assert writes==["PlaylistAdd","PlaylistRemove","PlaylistAdd"]
    test_track=base/"TEST_R_15kHz_-100dBFS_176400_PCM32_2s.wav"
    test_track.write_bytes(b"wrong test")
    queue.insert(0,str(test_track))
    assert inspect().get("queueProblem") and len(writes)==3
    test_track.write_bytes(tone)
    assert inspect().get("queueProblem") and len(writes)==3
    queue.pop(0)
    receipt["sweepSha"]=sha
    current=names[0]
    assert action(action="volume",level=-30,expectedLevel=-37,previous=current).get("transport")=="level"
    assert action(action="volume",level=-24,expectedLevel=-37,previous=current).get("problem")
    assert inspect(action="sweep",expectedLevel=-30,previous=current).get("problem")
    current=names[1]
    assert inspect(action="sweep",expectedLevel=-31,previous=current).get("problem")
    assert inspect(action="sweep",expectedLevel=-30,previous=current).get("transport")=="playAcknowledged"
    assert inspect(action="sweep",expectedLevel=-30,previous=current).get("problem")
    assert action(action="stop").get("transport")=="stopped"
    assert transports==["Volume","Play","Stop"]
    print("PASS: reviewed master gain, stale gain, MUTE refusal, single Play, Stop")
    current=names[0]
    volume=status_volume="-37"
    sweep.write_bytes(b"tampered")
    assert inspect().get("queueProblem")
    sweep.unlink()
    assert inspect().get("queueProblem")
    if len(sys.argv)>2:
        log=settings.parent/"HQPlayer5Desktop.log"
        log.write_bytes(Path(sys.argv[2]).read_bytes())
        current=""
        rep=action()
        last=rep["lastPlayback"]
        assert last["historical"] and last["startedLocal"].endswith("19:45:06") and last["stoppedLocal"].endswith("19:45:12")
        assert last["format"]==dict(rateHz=176400,bits=32,channels=8,encoding="pcm") and last["volumeDb"]==-37
        assert last["gainsDb"]=={str(i):-200 for i in range(1,9)} and len(last["filters"])==6
        assert rep["canMute"] and not rep.get("verified")
        current=names[0]
        print("PASS: two MUTE runs, stopped PCM, 8 gains, 6 filters, blank live profile")
    queue.clear()
    print("PASS: tracks_total=0, add, lost response, duplicates, reordering, SHA, sample rate, side, different URI, third party, stale plan")
    run(1,"")
    run(0,ok=True,writes=1)
    for i in [1,2,3,0]:
        run(i,current,ok=True,writes=1)
    state = "2"
    run(1,current)
    run(0)
    state,convolution = "0","1"
    run(1,current)
    convolution,disagree = "0",True
    run(1,current)
    disagree,stale = False,True
    run(1,current,writes=1)
    stale = False
    run(2,"changed")
    settings.write_bytes(xml.replace(b"-200.000000", b"-20.000000",1))
    run(2,current)
    settings.write_bytes(xml)
    wav = folder/"protection/01.wav"
    wav.write_bytes(wav.read_bytes()+b"changed")
    assert not run(2,current).get("synced")
    wav.unlink()
    run(3,current)
    server.shutdown()
    print("PASS: inactive processors, malformed and active rejection, empty API to explicit MUTE, channel diagnostics, backup, apply, restore offline, queued sweep SHA and tampering, sync, import, MUTE, all bands, MUTE, stop/Convolution guard, dual readback, stale profile, altered settings, corrupt/missing WAV")
