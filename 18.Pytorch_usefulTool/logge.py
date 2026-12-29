import os
import sys
from pathlib import Path

class Logger:
    def __init__(self, filename=Path(__file__).parent / "log.txt"):
        self.terminal = sys.stdout
        self.log = open(filename, "a")
        
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
    
    def flush(self):
        pass
    
sys.stdout = Logger()

print("This will be logged to both the terminal and the log file.")