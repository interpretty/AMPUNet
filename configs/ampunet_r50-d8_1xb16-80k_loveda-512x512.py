_base_ = [
    './_base_/ampunet_r50-d8.py',
    'mmseg::_base_/datasets/loveda.py',
]

train_dataloader = dict(batch_size=16)
model = dict(
    decode_head=dict(num_classes=7), auxiliary_head=dict(num_classes=7))
