# Copyright (c) OpenMMLab. All rights reserved.
"""AI-TOD v2 (Xu et al., ISPRS J. 2022) in Ultralytics YOLO layout.

The dataset is distributed by third parties as ``images/<split>/*.png`` plus
``labels/<split>/*.txt`` with one ``class cx cy w h`` row per object,
normalised to the image size (horizontal boxes). This loader reads that layout
directly, so no conversion step is needed, and returns the boxes as
axis-aligned quadrilaterals like :class:`DOTADataset` does, so the DOTA
pipelines (``box_type='qbox'`` then ``ConvertBoxType`` to ``rbox``) apply
unchanged.
"""

import glob
import os.path as osp
import struct

from mmrotate.registry import DATASETS

from ..dota import DOTADataset

PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'


def png_size(path: str) -> tuple[int, int]:
    """``(width, height)`` of a PNG from its IHDR chunk (reads 24 bytes)."""
    with open(path, 'rb') as f:
        head = f.read(24)
    if len(head) < 24 or head[:8] != PNG_SIGNATURE or head[12:16] != b'IHDR':
        raise ValueError(f'{path} is not a PNG file')
    width, height = struct.unpack('>II', head[16:24])
    return int(width), int(height)


def yolo_to_qbox(cx: float, cy: float, w: float, h: float, img_w: int, img_h: int) -> list[float]:
    """Normalised YOLO box to the 4 corners ``x1 y1 x2 y1 x2 y2 x1 y2`` (pixels)."""
    x1, x2 = (cx - w / 2) * img_w, (cx + w / 2) * img_w
    y1, y2 = (cy - h / 2) * img_h, (cy + h / 2) * img_h
    return [x1, y1, x2, y1, x2, y2, x1, y2]


@DATASETS.register_module()
class AITODv2Dataset(DOTADataset):
    """AI-TOD v2 from YOLO-format labels.

    ``ann_file`` is the folder of label files (e.g. ``labels/train/``) and
    ``data_prefix['img_path']`` the folder of images (e.g. ``images/train/``).
    Every image is listed; an image without a label file, or with an empty
    one, has no instances (``filter_cfg=dict(filter_empty_gt=True)`` drops
    those from training). With ``ann_file=''`` only the images are listed.

    Args:
        img_size (tuple[int, int], optional): ``(width, height)`` of every
            image. AI-TOD tiles are all 800 x 800; when ``None`` (default) the
            size is read from each PNG header.
        min_size (float): Boxes whose width or height in pixels is not above this
            are dropped. Defaults to 0 (only zero-size boxes are dropped).
        **kwargs: :class:`DOTADataset` arguments (``img_suffix`` defaults to
            ``'png'``).
    """

    METAINFO = {
        'classes': (
            'airplane',
            'bridge',
            'storage-tank',
            'ship',
            'swimming-pool',
            'vehicle',
            'person',
            'wind-mill',
        ),
        'palette': [
            (165, 42, 42),
            (189, 183, 107),
            (255, 0, 255),
            (138, 43, 226),
            (0, 255, 255),
            (0, 255, 0),
            (255, 128, 0),
            (255, 193, 193),
        ],
    }

    def __init__(
        self,
        img_size: tuple[int, int] | None = None,
        min_size: float = 0.0,
        **kwargs: object,
    ) -> None:
        self.img_size = tuple(img_size) if img_size is not None else None
        self.min_size = min_size
        super().__init__(**kwargs)

    def load_data_list(self) -> list[dict]:
        """One entry per image, with its YOLO boxes as qbox instances."""
        img_dir = self.data_prefix['img_path']
        img_files = sorted(glob.glob(osp.join(img_dir, f'*.{self.img_suffix}')))
        if not img_files:
            raise ValueError(f'No *.{self.img_suffix} images in {img_dir}')
        num_classes = len(self.metainfo['classes'])
        data_list = []
        for img_path in img_files:
            img_name = osp.basename(img_path)
            img_id = osp.splitext(img_name)[0]
            data_info: dict = dict(img_id=img_id, file_name=img_name, img_path=img_path)
            if self.ann_file == '':
                data_info['instances'] = [dict(bbox=[], bbox_label=[], ignore_flag=0)]
                data_list.append(data_info)
                continue
            label_path = osp.join(self.ann_file, f'{img_id}.txt')
            rows = []
            if osp.isfile(label_path):
                with open(label_path) as f:
                    rows = [line.split() for line in f if line.strip()]
            img_w, img_h = self.img_size or (png_size(img_path) if rows else (0, 0))
            data_info['width'], data_info['height'] = img_w, img_h
            instances = []
            for row in rows:
                label = int(row[0])
                if not 0 <= label < num_classes:
                    raise ValueError(f'{label_path}: class id {label} out of range')
                cx, cy, w, h = (float(v) for v in row[1:5])
                if w * img_w <= self.min_size or h * img_h <= self.min_size:
                    continue
                instances.append(
                    dict(
                        bbox=yolo_to_qbox(cx, cy, w, h, img_w, img_h),
                        bbox_label=label,
                        ignore_flag=0,
                    )
                )
            data_info['instances'] = instances
            data_list.append(data_info)
        return data_list
