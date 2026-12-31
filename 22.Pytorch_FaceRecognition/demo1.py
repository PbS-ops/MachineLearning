import subprocess
from pathlib import Path
from PIL import Image

def video2mp3(file_name):
    outfile_name = Path(file_name).with_suffix('.mp3')
    command = f'ffmpeg -i {file_name} -vn -acodec libmp3lame -ac 2 -ab 160k -ar 48000 {outfile_name}'
    subprocess.call(command, shell=True)

def video_add_mp3(file_name, mp3_file_name):
    outfile_name = Path(file_name).with_suffix('.mp4')
    command = f'ffmpeg -i {file_name} -i {mp3_file_name} -c:v copy -c:a aac -strict experimental {outfile_name}'
    subprocess.call(command, shell=True)