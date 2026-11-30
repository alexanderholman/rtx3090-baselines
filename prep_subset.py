"""Write /tmp/train264_20.xyz: first 20 train frames with 264 atoms."""
from ase.io import read, write
frames = [a for a in read("/home/hatch/workspace/mace-test/dataset_clean/train.xyz", index=":") if len(a) == 264][:20]
write("/tmp/train264_20.xyz", frames)
print("subset:", len(frames), "frames,", len(frames[0]), "atoms each")
