import numpy as np
import torch
import random
import cv2


class Scale(object):
    def __init__(self, wi, he):
        self.w = wi
        self.h = he

    def __call__(self, img, label):
        img = cv2.resize(img, (self.w, self.h))
        label = cv2.resize(label, (self.w, self.h), interpolation=cv2.INTER_NEAREST)
        return [img, label]

class RandomRotate90(object):
    """
    随机旋转 90, 180, 270 度
    这对遥感图像（特别是建筑物）非常有效，能大幅增加数据多样性。
    """

    def __call__(self, image, label):
        # 随机产生 0, 1, 2, 3 四种情况
        # 0: 不转
        # 1: 90度
        # 2: 180度
        # 3: 270度
        k = np.random.randint(0, 4)

        if k > 0:
            # np.rot90 默认是对前两个维度(H, W)旋转
            # image shape: (H, W, C), label shape: (H, W)
            image = np.rot90(image, k).copy()
            label = np.rot90(label, k).copy()

        return [image, label]
class RandomCropResize(object):
    def __init__(self, crop_area):
        self.cw = crop_area
        self.ch = crop_area

    def __call__(self, img, label):
        if random.random() < 0.5:
            h, w = img.shape[:2]
            x1 = random.randint(0, self.ch)
            y1 = random.randint(0, self.cw)

            img_crop = img[y1:h - y1, x1:w - x1]
            label_crop = label[y1:h - y1, x1:w - x1]

            img_crop = cv2.resize(img_crop, (w, h))
            label_crop = cv2.resize(label_crop, (w, h), interpolation=cv2.INTER_NEAREST)

            return img_crop, label_crop
        else:
            return [img, label]


class RandomFlip(object):
    def __call__(self, image, label):
        if random.random() < 0.5:
            image = cv2.flip(image, 0)
            label = cv2.flip(label, 0)
        if random.random() < 0.5:
            image = cv2.flip(image, 1)
            label = cv2.flip(label, 1)
        return [image, label]


class RandomExchange(object):
    """随机交换前后时相"""

    def __call__(self, image, label):
        if random.random() < 0.5:
            # 假设前3个通道是pre,后3个通道是post
            channels = image.shape[2]
            if channels == 6:  # 只对标准6通道数据交换
                pre_img = image[:, :, 0:3]
                post_img = image[:, :, 3:6]
                image = np.concatenate((post_img, pre_img), axis=2)
        return [image, label]


class Normalize(object):
    """
    支持单模态和多模态的归一化
    """

    def __init__(self, mean=None, std=None):
        # 默认ImageNet统计量(用于光学图像)
        if mean is None:
            self.mean = [0.406, 0.456, 0.485, 0.406, 0.456, 0.485]
        else:
            self.mean = mean

        if std is None:
            self.std = [0.225, 0.224, 0.229, 0.225, 0.224, 0.229]
        else:
            self.std = std

    def __call__(self, image, label):
        image = image.astype(np.float32)
        image = image / 255.0
        label = np.ceil(label / 255.0)

        channels = image.shape[2]

        # 根据通道数灵活归一化
        if channels == 6:
            # 标准6通道(双光学 或 光学+SAR复制)
            for i in range(6):
                image[:, :, i] = (image[:, :, i] - self.mean[i]) / self.std[i]
        elif channels > 6:
            # 多模态场景,扩展归一化策略
            # 前3通道用光学统计量,其他通道用独立策略
            for i in range(3):
                image[:, :, i] = (image[:, :, i] - self.mean[i]) / self.std[i]
            for i in range(3, channels):
                # 对额外模态使用简单归一化
                mean_val = self.mean[i] if i < len(self.mean) else 0.5
                std_val = self.std[i] if i < len(self.std) else 0.5
                image[:, :, i] = (image[:, :, i] - mean_val) / std_val
        else:
            # 其他情况简单归一化
            image = (image - 0.5) / 0.5

        return [image, label]


class GaussianNoise(object):
    def __init__(self, std=0.05):
        self.std = std

    def __call__(self, image, label):
        noise = np.random.normal(loc=0, scale=self.std, size=image.shape)
        image = image + noise.astype(np.float32)
        return [image, label]


class ToTensor(object):
    def __init__(self, scale=1):
        self.scale = scale

    def __call__(self, image, label):
        if self.scale != 1:
            h, w = label.shape[:2]
            image = cv2.resize(image, (int(w), int(h)))
            label = cv2.resize(label, (int(w / self.scale), int(h / self.scale)),
                               interpolation=cv2.INTER_NEAREST)

        # BGR转RGB
        image = image[:, :, ::-1].copy()
        image = image.transpose((2, 0, 1))
        image_tensor = torch.from_numpy(image)
        label_tensor = torch.LongTensor(np.array(label, dtype=np.int64)).unsqueeze(dim=0)

        return [image_tensor, label_tensor]


class Compose(object):
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, *args):
        for t in self.transforms:
            args = t(*args)
        return args