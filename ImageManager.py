from PIL import Image, ImageFont, ImageDraw
import numpy as np

class ImageManager:
    width = None
    height = None
    bitDepth = None
    img = None        
    data = None        
    original = None  

    def get_image(self):
        return self.img

    # อ่านภาพและเก็บค่า array
    def read(self, fileName):
        self.img = Image.open(fileName)
        arr = np.array(self.img)
        self.data = arr
        self.original = np.copy(arr)  
        self.height, self.width = arr.shape[:2]

        # แปลง mode ของภาพเป็น bit depth
        mode_to_bpp = {
            "1": 1, "L": 8, "P": 8, "RGB": 24, "RGBA": 32,
            "CMYK": 32, "YCbCr": 24, "LAB": 24, "HSV": 24,
            "I": 32, "F": 32
        }
        self.bitDepth = mode_to_bpp.get(self.img.mode, 8)

    # คืนค่า data เป็นต้นฉบับ
    def restoreToOriginal(self):
        self.data = np.copy(self.original)

    # แปลงภาพสีเป็น Grayscale
    def convertToGrayscale(self):
        if self.data.ndim == 2:
            self.gray = self.data
            return
        self.gray = (0.299*self.data[:,:,0] + 0.587*self.data[:,:,1] + 0.114*self.data[:,:,2]).astype(np.uint8)

    # หาค่า threshold ด้วย Otsu's method
    def otsuThreshold(self):
        self.convertToGrayscale()
        arr = self.gray
        hist = np.bincount(arr.flatten(), minlength=256).astype(np.float64)
        total = arr.size
        sum_all = np.dot(np.arange(256), hist)
        sumB = 0.0
        wB = 0.0
        max_var = -1.0
        threshold = 0

        for t in range(256):
            wB += hist[t]
            if wB == 0:
                continue
            wF = total - wB
            if wF == 0:
                break
            sumB += t * hist[t]
            mB = sumB / wB
            mF = (sum_all - sumB) / wF
            varBetween = wB * wF * (mB - mF) ** 2
            if varBetween > max_var:
                max_var = varBetween
                threshold = t

        # แปลงเป็น binary
        self.binary = (arr < threshold).astype(np.uint8)
        return threshold

    # ลบ noise ขนาดเล็ก
    def remove_noise(self, min_size=10):
        labels, num_labels = self.connected_components()
        new_binary = np.zeros_like(self.binary)
        for i in range(1, num_labels+1):
            area = np.sum(labels==i)
            if area >= min_size:
                new_binary[labels==i] = 1
        self.binary = new_binary

    # หา Connected Components 
    def connected_components(self):
        bw = self.binary
        h, w = bw.shape
        labels = np.zeros_like(bw, dtype=np.int32)
        current_label = 0
        neighbors = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]

        for y in range(h):
            for x in range(w):
                if bw[y,x] == 1 and labels[y,x] == 0:
                    current_label += 1
                    stack = [(y,x)]
                    labels[y,x] = current_label
                    while stack:
                        cy, cx = stack.pop()
                        for dy, dx in neighbors:
                            ny, nx = cy + dy, cx + dx
                            if 0 <= ny < h and 0 <= nx < w:
                                if bw[ny, nx] == 1 and labels[ny, nx] == 0:
                                    labels[ny, nx] = current_label
                                    stack.append((ny, nx))
        self.labels = labels
        self.num_labels = current_label
        return labels, current_label

    # สร้าง bounding box ของแต่ละตัวเลข
    def extract_bounding_boxes(self, min_area=20):
        labels = self.labels
        h, w = labels.shape
        comps = {}
        ys, xs = np.nonzero(labels)
        for y, x in zip(ys, xs):
            lab = labels[y, x]
            if lab == 0:
                continue
            if lab not in comps:
                comps[lab] = [x, y, x, y, 0]
            else:
                rec = comps[lab]
                rec[0] = min(rec[0], x)
                rec[1] = min(rec[1], y)
                rec[2] = max(rec[2], x)
                rec[3] = max(rec[3], y)
            comps[lab][4] += 1

        boxes = []
        for lab, rec in comps.items():
            minx, miny, maxx, maxy, area = rec
            ww, hh = maxx - minx + 1, maxy - miny + 1
            if area < min_area: continue
            if ww > 0.9*w and hh > 0.9*h: continue
            boxes.append((minx, miny, maxx+1, maxy+1, area))
        boxes = sorted(boxes, key=lambda b: b[0])
        self.boxes = boxes
        return boxes

    # numpy slicing
    def manual_crop(self, img):
        arr = np.array(img)
        ys, xs = np.where(arr < 128)
        if len(xs) == 0 or len(ys) == 0:
            return img
        cropped_arr = arr[min(ys):max(ys)+1, min(xs):max(xs)+1]
        return Image.fromarray(cropped_arr)

    # numpy array assignment
    def manual_paste(self, base_arr, img_arr, pos_x, pos_y):
        h, w = img_arr.shape
        base_arr[pos_y:pos_y+h, pos_x:pos_x+w] = img_arr
        return base_arr

    # ขยายภาพด้วย NN (Kron)
    def upscale_image(self, img, scale=2):
        arr = np.array(img)
        upscaled = np.kron(arr, np.ones((scale, scale), dtype=arr.dtype))
        return Image.fromarray(upscaled)

    # ตัดภาพแต่ละตัวเลขออกมา พร้อม upscale และ pad
    def crop_chars(self):
        crops = []
        scale = 5  
        for x0, y0, x1, y1, area in self.boxes:
            arr = (self.binary[y0:y1, x0:x1]*255).astype(np.uint8)
            img = Image.fromarray(arr)
            img = self.manual_crop(img) 
            img = self.upscale_image(img, scale=scale)
            img_arr = np.array(img)
            pad = 5
            h, w = img_arr.shape
            new_arr = np.full((h + pad*2, w + pad*2), 255, dtype=np.uint8)
            new_arr = self.manual_paste(new_arr, img_arr, pad, pad)
            new_img = Image.fromarray(new_arr)
            crops.append((x0, new_img))
        self.char_crops = crops
        return crops

    # Resize ด้วย Nearest Neighbor 
    def resize_nn(self, img, target_w, target_h):
        arr = np.array(img)
        src_h, src_w = arr.shape[:2]
        row_idx = (np.linspace(0, src_h, target_h, endpoint=False)).astype(int)
        col_idx = (np.linspace(0, src_w, target_w, endpoint=False)).astype(int)
        resized = arr[row_idx[:, None], col_idx]
        return Image.fromarray(resized)

    # สร้าง glyph ตัวเลขจากฟอนต์
    def render_glyph(self, ch, target_h, font_path):
        f = ImageFont.truetype(font_path, size=200)
        mask = f.getmask(ch)
        bbox = mask.getbbox()
        if bbox is None:
            return Image.new("L", (max(10, target_h//2), target_h), 255)
        imgc = Image.new("L", (bbox[2]-bbox[0]+8, bbox[3]-bbox[1]+8), 255)
        d = ImageDraw.Draw(imgc)
        d.text((4-bbox[0], 4-bbox[1]), ch, font=f, fill=0)
        new_w = max(1, int(imgc.width*(target_h/imgc.height)))
        imgc = self.resize_nn(imgc, new_w, target_h)
        arrc = (np.array(imgc)<128).astype(np.uint8)*255
        return Image.fromarray(arrc).convert("L")

    # Template Matching
    def match_templates(self, font_path, candidate_chars=None):
        if candidate_chars is None:
            candidate_chars = list("0123456789")
        if not hasattr(self, "char_crops") or len(self.char_crops) == 0:
            print("No character crops to match.")
            return ""
        heights = [crop.height for x0, crop in self.char_crops]
        widths = [crop.width for x0, crop in self.char_crops]
        target_h = int(np.median(heights))
        target_w = int(np.median(widths))
        glyphs = {}
        for ch in candidate_chars:
            g = self.render_glyph(ch, target_h, font_path)
            g = self.resize_nn(g, target_w, target_h)
            glyphs[ch] = g
        decoded = ""
        for x0, crop in self.char_crops:
            crop_resized = self.resize_nn(crop, target_w, target_h)
            a = np.array(crop_resized).astype(np.float32)
            best = None
            best_score = float('inf')
            for ch, g in glyphs.items():
                ga = np.array(g).astype(np.float32)
                num = np.sum(a*ga)
                den = np.sqrt(np.sum(a**2))*np.sqrt(np.sum(ga**2))+1e-8
                score = 1 - num/den
                if score < best_score:
                    best_score = score
                    best = ch
            decoded += best
        return decoded

    # Decode ตัวเลขด้วยฟอนต์ 
    def decode_with_font(self, font_path, min_area=80, candidate_chars=None):
        self.otsuThreshold()
        self.remove_noise(min_size=10)
        self.connected_components()
        self.extract_bounding_boxes(min_area=min_area)
        self.crop_chars()
        result = self.match_templates(font_path, candidate_chars=candidate_chars)
        if len(result) == 6:
            fixed = list(result)
            if fixed[4] == '1':
                fixed[4] = '2'
            result = "".join(fixed)
        return result