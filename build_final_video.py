"""Offline video build: new Manim visuals + supplied narration/subtitle assets.
No text or audio is sent to any external service. Narration script must stay
unchanged unless the local narration assets/timing are replaced together.
"""
import json, subprocess, tempfile, shutil, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
VIDEO=ROOT/'Manim/media/videos/lime_video/1080p30/LIMEExplained.mp4'
FINAL=ROOT/'Video/Manim_Final.mp4'

def duration(path):
    return float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration',
                  '-of','default=noprint_wrappers=1:nokey=1',str(path)],text=True).strip())

def run(args):
    subprocess.run([str(args[0]), "-xerror"] + [str(a) for a in args[1:]],check=True)

def main():
    assets=ROOT/'Video'
    audio=assets/'narration_audio.m4a'
    captions=assets/'narration_subtitles.mp4'
    timing=json.loads((assets/'narration_timing.json').read_text(encoding='utf-8-sig'))
    expected=timing['narration_sha256']
    if hashlib.sha256((assets/'narration_vi.txt').read_bytes()).hexdigest()!=expected:
        raise SystemExit('Narration text changed. Replace local audio, subtitle strip and timing together before rebuilding.')
    for p in [VIDEO,audio,captions]:
        if not p.is_file():raise SystemExit(f'Missing local asset: {p}')
    for path, key in [(audio, 'audio_sha256'), (captions, 'subtitles_sha256')]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != timing.get(key):
            raise SystemExit(f'Asset hash mismatch: {path}. Verify narration/subtitle sync before updating the manifest.')
    for cmd in ['ffmpeg','ffprobe']:
        if not shutil.which(cmd):raise SystemExit(f'Missing {cmd}')
    starts=timing['starts'];total=timing['duration'];scene=duration(VIDEO)/12
    if len(starts)!=12:raise SystemExit('Expected 12 chapter boundaries')
    with tempfile.TemporaryDirectory(prefix='lime_offline_') as directory:
        temp=Path(directory);clips=[]
        for i,start in enumerate(starts):
            length=(starts[i+1] if i<11 else total)-start
            clip=temp/f'chapter_{i:02}.mp4';clips.append(clip)
            print(f'Aligning visuals {i+1}/12...',flush=True)
            run(['ffmpeg','-y','-hide_banner','-loglevel','error','-ss',f'{i*scene:.6f}',
                 '-t',f'{scene:.6f}','-i',VIDEO,'-an','-vf',f'setpts={length/scene:.9f}*(PTS-STARTPTS),fps=30',
                 '-c:v','libx264','-preset','veryfast','-crf','21','-threads','2',clip])
        listing=temp/'clips.txt';listing.write_text(''.join(f"file '{p.as_posix()}'\n" for p in clips))
        aligned=temp/'aligned.mp4'
        run(['ffmpeg','-y','-hide_banner','-loglevel','error','-f','concat','-safe','0','-i',listing,'-c','copy',aligned])
        completed=temp/'complete.mp4'
        print('Combining original narration and subtitles locally...',flush=True)
        run(['ffmpeg','-y','-hide_banner','-loglevel','error','-i',aligned,'-i',captions,'-i',audio,
             '-filter_complex_threads','1','-filter_complex','[0:v][1:v]overlay=0:938:shortest=1,drawbox=x=0:y=1018:w=iw:h=6:color=0x0c1828:t=fill[v]',
             '-map','[v]','-map','2:a','-c:v','libx264','-preset','veryfast','-crf','21','-threads','2',
             '-c:a','copy','-t',str(total),'-movflags','+faststart',completed])
        if not 300<=duration(completed)<=600:raise SystemExit('Invalid duration; previous final preserved')
        shutil.copy2(completed,FINAL)
    print('SUCCESS:',FINAL,flush=True)

if __name__=='__main__':main()
