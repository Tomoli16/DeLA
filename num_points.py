import torch
import glob
import os

# Pfad zu deinem s3dis-Ordner
s3dis_path = "S3DIS/data/s3dis/*.pt"
scannet_path = "ScanNetV2/data/scannetv2/*.pt"

dataset = "s3dis"
if(dataset == "s3dis"):
    path = s3dis_path
elif(dataset == "scannet"):
    path = scannet_path

files = glob.glob(path)

total_points = 0
num_files = 0

for f in files:
    data = torch.load(f)
    # Annahme: data ist ein dict mit Key 'coord' oder direkt ein Tensor
    if isinstance(data, dict):
        if "coord" in data:
            coords = data["coord"]
        elif "points" in data:
            coords = data["points"]
        else:
            raise KeyError(f"{f}: Keine 'coord' oder 'points' Keys gefunden (Keys: {data.keys()})")
    else:
        coords = data
    
    num_points = coords[0].shape[0]
    total_points += num_points
    num_files += 1
    print(f"{os.path.basename(f)}: {num_points} Punkte")

avg_points = total_points / num_files if num_files > 0 else 0
print(f"\nDurchschnittliche Anzahl Punkte pro Szene: {avg_points:.0f}")
