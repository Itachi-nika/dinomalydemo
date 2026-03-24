from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image


def main():
    output_dir = Path("./outputs")
    print("doesoutputs-mapp exist?", output_dir.exists())

    if output_dir.exists():
        for p in sorted(output_dir.rglob("*"))[:100]:
            print(p)

    image_paths = sorted(
        Path("./outputs").rglob("images/test/broken_large/*.png")
    )[:4]

    if not image_paths:
        print("No results found.")
        return

    plt.figure(figsize=(16, 10))
    for i, path in enumerate(image_paths, 1):
        img = Image.open(path)
        plt.subplot(2, 2, i)
        plt.imshow(img)
        plt.title(path.name)
        plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()