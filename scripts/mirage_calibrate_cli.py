import matplotlib.pyplot as plt

img = plt.imread(r"D:\cs2-automation\maps\de_mirage.png")

fig, ax = plt.subplots(figsize=(8,8))
ax.imshow(img)

print("Click 2 known world positions in this order:")
print("1) CT spawn center")
print("2) T spawn center")

points = plt.ginput(2)
print("Pixel coords:", points)

plt.show()
