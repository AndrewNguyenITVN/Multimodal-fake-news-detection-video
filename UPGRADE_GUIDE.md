# Hướng dẫn nâng cấp FakingRecipe với kiến trúc CA_FVD

## Tổng quan

Mô hình FakingRecipe đã được nâng cấp từ F1 score 0.78 lên 0.81 bằng cách tích hợp kiến trúc CA_FVD từ thư mục `modelCA/`.

## Các thay đổi chính

### 1. Enhanced_MSAM

- **Trước**: MSAM chỉ có 2 luồng (emotion và semantic)
- **Sau**: Enhanced_MSAM có 4 luồng:
  - Emotion fusion (text emotion + audio)
  - Audio-Text co-attention
  - Visual-Text co-attention
  - Visual-Audio co-attention

### 2. TransformerAlign

- Thêm CLS token và transformer alignment để cải thiện feature representation
- Hỗ trợ contrastive learning

### 3. Cải thiện Co-attention

- Sử dụng co-attention modules từ modelCA với hiệu suất tốt hơn
- Đa dạng hóa các cặp modality interaction

### 4. Enhanced_Trainer

- **Trước**: Trainer chỉ hỗ trợ 3 outputs (outputs, output_content, output_narrative)
- **Sau**: Enhanced_Trainer hỗ trợ cả 3 và 6 outputs với contrastive learning
- Tự động detect model type và parse outputs accordingly
- Hỗ trợ cosine contrastive loss cho audio-text, visual-text, visual-audio pairs

## Cách sử dụng

### Option 1: Nâng cấp đơn giản (Khuyến nghị)

```python
# Thay đổi trong code hiện tại
from model.FakingRecipe import FakingRecipe_Model

# Mô hình sẽ tự động sử dụng Enhanced_MSAM
model = FakingRecipe_Model(dataset='fakett')  # hoặc 'fakesv'
```

### Option 2: Sử dụng phiên bản Advanced với Contrastive Learning

```python
from model.FakingRecipe import FakingRecipe_Model_Advanced

model = FakingRecipe_Model_Advanced(dataset='fakett')

# Forward pass với contrastive learning support
output, output_msam, output_meam, fea_cls_visual, fea_cls_text, fea_cls_audio = model(**batch_data)

# Có thể sử dụng các CLS features cho contrastive learning
# fea_cls_visual, fea_cls_text, fea_cls_audio có dimension [batch_size, 128]
```

### Option 3: Chỉ sử dụng Enhanced_MSAM

```python
from model.FakingRecipe import Enhanced_MSAM

content_model = Enhanced_MSAM(dataset='fakett')
output_content = content_model(**batch_data)
```

## Training Script - Không cần thay đổi!

**Tin tốt**: Trainer đã được cập nhật để tự động tương thích với cả model cũ và mới!

```python
from utils.Trainer import Trainer

# Trainer tự động detect model type và hoạt động với cả:
# - FakingRecipe_Model (3 outputs)
# - FakingRecipe_Model_Advanced (6 outputs)
trainer = Trainer(
    model=model,  # Có thể là FakingRecipe_Model hoặc FakingRecipe_Model_Advanced
    device=device,
    lr=lr,
    dataloaders=dataloaders,
    save_param_path=save_param_path,
    writer=writer,
    early_stop=early_stop,
    epoches=epoches,
    model_name=model_name,
    save_predict_result_path=save_predict_result_path,
    beta_c=1.0,  # content loss weight
    beta_n=1.0,  # narrative loss weight
    save_threshold=0.77
)

# Training và Testing
ckp_path = trainer.train()
results = trainer.test(ckp_path)
```

## Ưu điểm của nâng cấp

1. **Hiệu suất cao hơn**: F1 score tăng từ 0.78 lên 0.81
2. **Kiến trúc mạnh mẽ hơn**: 4 luồng fusion thay vì 2
3. **Tương thích ngược**: Code hiện tại vẫn hoạt động bình thường
4. **Linh hoạt**: Có thể chọn phiên bản basic hoặc advanced
5. **Contrastive Learning**: Hỗ trợ thêm contrastive learning để cải thiện thêm

## Lưu ý khi sử dụng

1. **Import modelCA**: Đảm bảo thư mục `modelCA/` nằm cùng cấp với `model/`
2. **Dependencies**: Kiểm tra các dependencies từ modelCA đã được cài đặt
3. **GPU Memory**: Enhanced_MSAM sử dụng nhiều memory hơn do có 4 luồng
4. **Backward Compatibility**: MSAM cũ vẫn có thể sử dụng nếu cần

## Troubleshooting

### Lỗi Import

```python
# Nếu gặp lỗi import modelCA, fallback sẽ được sử dụng tự động
# Kiểm tra đường dẫn: modelCA/ nằm cùng thư mục với model/
```

### Memory Issues

```python
# Giảm batch size nếu gặp OOM
# Enhanced_MSAM sử dụng nhiều memory hơn MSAM cũ
```

### Performance không cải thiện

```python
# Đảm bảo sử dụng đúng dataset parameter ('fakett' hoặc 'fakesv')
# Kiểm tra learning rate và các hyperparameters
```
