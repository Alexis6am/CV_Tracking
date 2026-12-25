from pathlib import Path

images = Path('training')

counter = 1
for item in images.iterdir():
    item.rename(images / ("image"+str(counter)+".JPEG"))
    counter+=1