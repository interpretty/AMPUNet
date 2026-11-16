_base_ = [
    './_base_/ampunet_r50-d8.py',
    'mmseg::_base_/datasets/vaihingen.py',
]

train_dataloader = dict(batch_size=16)
model = dict(
    decode_head=dict(num_classes=6), auxiliary_head=dict(num_classes=6))
