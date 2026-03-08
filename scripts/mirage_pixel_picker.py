import matplotlib.pyplot as plt

img = plt.imread(r"D:\cs2-automation\maps\de_mirage.png")

fig, ax = plt.subplots(figsize=(8,8))
ax.imshow(img)

print("Click rectangle corners (top-left, bottom-right)")
points = plt.ginput(2)

print("Pixel rectangle:", points)
plt.show()
