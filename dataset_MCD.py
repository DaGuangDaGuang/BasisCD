import cv2
import numpy as np
import torch
import torch.utils.data


class Dataset(torch.utils.data.Dataset):


    def __init__(self, dataset, file_root='data/', transform=None):
        list_file = f'{file_root}/{dataset}/list/{dataset}.txt'
        lines = open(list_file).read().splitlines()

        self.file_list = []
        self.modal_flags = []

        for line in lines:
            parts = line.split(',')
            if len(parts) == 3:
                img_name = parts[0]
                optical_flag = int(parts[1])
                sar_flag = int(parts[2])
                self.file_list.append(img_name)
                self.modal_flags.append((optical_flag, sar_flag))
            else:
                self.file_list.append(parts[0])
                self.modal_flags.append((0, 0))

        self.file_root = file_root
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.file_list)

    @staticmethod
    def _read_color(path):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f'Failed to read image: {path}')
        return img

    @staticmethod
    def _read_gray_as_3ch(path):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f'Failed to read image: {path}')
        img = np.expand_dims(img, axis=2)
        img = np.repeat(img, 3, axis=2)
        return img

    def __getitem__(self, idx):
        img_name = self.file_list[idx]
        optical_flag, sar_flag = self.modal_flags[idx]

        a_path = f'{self.file_root}/{self.dataset}/A/{img_name}'
        b_path = f'{self.file_root}/{self.dataset}/B/{img_name}'
        label_path = f'{self.file_root}/{self.dataset}/label/{img_name}'


        if optical_flag == 0 and sar_flag == 0:
            pre_image = self._read_color(a_path)
            post_image = self._read_color(b_path)

        elif optical_flag == 0 and sar_flag == 1:
            pre_image = self._read_color(a_path)
            post_image = self._read_gray_as_3ch(b_path)

        elif optical_flag == 1 and sar_flag == 0:
            pre_image = self._read_gray_as_3ch(a_path)
            post_image = self._read_color(b_path)

        else:
            # 两个时相都是灰度/非光学模态时，也统一扩成 3 通道
            pre_image = self._read_gray_as_3ch(a_path)
            post_image = self._read_gray_as_3ch(b_path)

        img = np.concatenate((pre_image, post_image), axis=2)

        label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
        if label is None:
            raise FileNotFoundError(f'Failed to read label: {label_path}')

        if self.transform:
            img, label = self.transform(img, label)

        t1_modal = 1 if optical_flag == 1 else 0
        t2_modal = 1 if sar_flag == 1 else 0
        data_type_token = torch.tensor([t1_modal, t2_modal], dtype=torch.long)


        return img, label, data_type_token

    def get_img_info(self, idx):
        img_name = self.file_list[idx]
        img = cv2.imread(f'{self.file_root}/{self.dataset}/A/{img_name}')
        if img is None:
            raise FileNotFoundError(f'Failed to read image: {self.file_root}/{self.dataset}/A/{img_name}')
        return {"height": img.shape[0], "width": img.shape[1]}


class MixedDataset(torch.utils.data.Dataset):
    """
    多数据集合并数据集。
    使用稳健的迭代方式查找 dataset_idx，避免 IndexError。
    """

    def __init__(self, datasets, sample_weights=None):
        self.datasets = datasets
        self.lengths = [len(d) for d in datasets]
        self.total_length = sum(self.lengths)
        self.sample_weights = sample_weights

    def __len__(self):
        return self.total_length

    def __getitem__(self, idx):
        if idx < 0:
            if -idx > len(self):
                raise ValueError("absolute value of index should not exceed dataset length")
            idx = len(self) + idx

        dataset_idx = 0
        sample_idx = idx

        for length in self.lengths:
            if sample_idx < length:
                break
            sample_idx -= length
            dataset_idx += 1

        if dataset_idx >= len(self.datasets):
            raise IndexError(f"Index {idx} out of range for MixedDataset of length {self.total_length}")

        img, label, data_type_token = self.datasets[dataset_idx][sample_idx]


        return img, label, data_type_token, dataset_idx