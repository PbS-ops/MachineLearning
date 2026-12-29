from tensorboardX import SummaryWriter
from pathlib import Path

writer = SummaryWriter(Path(__file__).parent / 'runs' / 'scalar_example')
for i in range(10):
    writer.add_scalar('quadratic', i**2, global_step=i)
    writer.add_scalar('exponential', 2**i, global_step=i)
writer.close()

