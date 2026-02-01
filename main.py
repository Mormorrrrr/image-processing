from ImageManager import ImageManager
from PIL import Image

if __name__ == "__main__":
    im = ImageManager()

    IMG_PATH = "/Users/paemikasrichaipetch/Desktop/kmitl/4/image final/FinalDIP67.bmp"
    FONT_PATH = "/Users/paemikasrichaipetch/Desktop/kmitl/4/image final/micrenc.ttf"

    # อ่านภาพ
    im.read(IMG_PATH)

    # แปลงเป็น binary ด้วย Otsu
    threshold = im.otsuThreshold()

    # ลบ noise
    im.remove_noise(min_size=10)

    denoised_img = Image.fromarray((im.binary*255).astype('uint8'))
    denoised_img.save("denoised_output.bmp")

    decoded = im.decode_with_font(FONT_PATH, min_area=80, candidate_chars=list("0123456789"))
    print("Decode:", decoded)
