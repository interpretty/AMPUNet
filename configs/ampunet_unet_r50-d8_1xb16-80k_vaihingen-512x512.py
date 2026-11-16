_base_ = './ampunet_r50-d8_1xb16-80k_vaihingen-512x512.py'

model = dict(decode_head=dict(type='AMPUNetUNetHead'))
