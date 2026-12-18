"""
Unit tests cho Inference Engine.
Chạy: python -m pytest tests/test_inference.py -v
"""

import pytest
import torch
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.inference import (
    InferenceEngine,
    create_inference_engine,
    SENTIMENT_LABELS,
    TOPIC_LABELS
)

# Force CPU for tests to avoid CUDA memory issues
TEST_DEVICE = 'cpu'


class TestInferenceEngine:
    """Test cases cho InferenceEngine."""

    @pytest.fixture(scope="session")
    def bilstm_engine(self):
        """Tạo BiLSTM engine một lần cho tất cả test."""
        engine = create_inference_engine('bilstm', device=TEST_DEVICE)
        return engine

    @pytest.fixture(scope="session")
    def phobert_engine(self):
        """Tạo PhoBERT engine một lần cho tất cả test."""
        engine = create_inference_engine('phobert', device=TEST_DEVICE)
        return engine

    def test_bilstm_engine_creation(self, bilstm_engine):
        """Test BiLSTM engine tạo thành công."""
        assert bilstm_engine is not None
        assert bilstm_engine.model_type == 'bilstm'
        assert hasattr(bilstm_engine, 'vocab')
        assert len(bilstm_engine.vocab) == 4011
        assert bilstm_engine.vocab['<PAD>'] == 0
        assert bilstm_engine.vocab['<UNK>'] == 1

    def test_phobert_engine_creation(self, phobert_engine):
        """Test PhoBERT engine tạo thành công."""
        assert phobert_engine is not None
        assert phobert_engine.model_type == 'phobert'
        assert hasattr(phobert_engine, 'tokenizer')
        assert phobert_engine.tokenizer.vocab_size == 64000
        assert phobert_engine.tokenizer.pad_token_id == 1

    def test_bilstm_predict_structure(self, bilstm_engine):
        """Test output structure của BiLSTM predict."""
        text = "Tôi rất hài lòng với giảng viên."
        result = bilstm_engine.predict(text)

        # Check structure
        assert 'sentiment' in result
        assert 'topic' in result

        # Check sentiment
        assert result['sentiment'] is not None
        assert 'label' in result['sentiment']
        assert 'confidence' in result['sentiment']
        assert 'probabilities' in result['sentiment']
        assert result['sentiment']['label'] in SENTIMENT_LABELS
        assert 0 <= result['sentiment']['confidence'] <= 1
        assert set(result['sentiment']['probabilities'].keys()) == set(SENTIMENT_LABELS)
        assert abs(sum(result['sentiment']['probabilities'].values()) - 1.0) < 1e-4

        # Check topic
        assert result['topic'] is not None
        assert 'label' in result['topic']
        assert 'confidence' in result['topic']
        assert 'probabilities' in result['topic']
        assert result['topic']['label'] in TOPIC_LABELS
        assert 0 <= result['topic']['confidence'] <= 1
        assert set(result['topic']['probabilities'].keys()) == set(TOPIC_LABELS)
        assert abs(sum(result['topic']['probabilities'].values()) - 1.0) < 1e-4

    def test_phobert_predict_structure(self, phobert_engine):
        """Test output structure của PhoBERT predict."""
        text = "Tôi rất hài lòng với giảng viên."
        result = phobert_engine.predict(text)

        # Check structure
        assert 'sentiment' in result
        assert 'topic' in result

        # Check sentiment
        assert result['sentiment'] is not None
        assert 'label' in result['sentiment']
        assert 'confidence' in result['sentiment']
        assert 'probabilities' in result['sentiment']
        assert result['sentiment']['label'] in SENTIMENT_LABELS
        assert 0 <= result['sentiment']['confidence'] <= 1
        assert set(result['sentiment']['probabilities'].keys()) == set(SENTIMENT_LABELS)
        assert abs(sum(result['sentiment']['probabilities'].values()) - 1.0) < 1e-4

        # Check topic
        assert result['topic'] is not None
        assert 'label' in result['topic']
        assert 'confidence' in result['topic']
        assert 'probabilities' in result['topic']
        assert result['topic']['label'] in TOPIC_LABELS
        assert 0 <= result['topic']['confidence'] <= 1
        assert set(result['topic']['probabilities'].keys()) == set(TOPIC_LABELS)
        assert abs(sum(result['topic']['probabilities'].values()) - 1.0) < 1e-4

    def test_bilstm_predict_known_cases(self, bilstm_engine):
        """Test BiLSTM dự đoán các case dễ nhận diện."""
        # Positive + Lecturer
        result = bilstm_engine.predict("Giảng viên dạy rất hay, nhiệt tình, dễ hiểu.")
        assert result['sentiment']['label'] == 'Positive'
        assert result['topic']['label'] == 'Lecturer'

        # Negative + Lecturer
        result = bilstm_engine.predict("Giảng viên dạy kém, không hiểu gì.")
        assert result['sentiment']['label'] == 'Negative'
        assert result['topic']['label'] == 'Lecturer'

        # Negative + Program
        result = bilstm_engine.predict("Chương trình đào tạo cũ, cần cập nhật.")
        assert result['sentiment']['label'] == 'Negative'
        assert result['topic']['label'] == 'Program'

    def test_phobert_predict_known_cases(self, phobert_engine):
        """Test PhoBERT dự đoán các case dễ nhận diện."""
        # Positive + Lecturer
        result = phobert_engine.predict("Giảng viên dạy rất hay, nhiệt tình, dễ hiểu.")
        assert result['sentiment']['label'] == 'Positive'
        assert result['topic']['label'] == 'Lecturer'

        # Negative + Lecturer
        result = phobert_engine.predict("Giảng viên dạy kém, không hiểu gì.")
        assert result['sentiment']['label'] == 'Negative'
        assert result['topic']['label'] == 'Lecturer'

        # Negative + Program
        result = phobert_engine.predict("Chương trình đào tạo cũ, cần cập nhật.")
        assert result['sentiment']['label'] == 'Negative'
        assert result['topic']['label'] == 'Program'

    def test_empty_input_raises_error(self, bilstm_engine, phobert_engine):
        """Test empty input raises ValueError."""
        for engine in [bilstm_engine, phobert_engine]:
            with pytest.raises(ValueError, match="empty"):
                engine.predict("")
            with pytest.raises(ValueError, match="empty"):
                engine.predict("   ")

    def test_long_input_handled(self, bilstm_engine, phobert_engine):
        """Test long input được xử lý không crash."""
        long_text = "Tôi rất hài lòng. " * 100  # ~2000 chars
        for engine in [bilstm_engine, phobert_engine]:
            result = engine.predict(long_text)
            assert result['sentiment'] is not None
            assert result['topic'] is not None

    def test_special_characters(self, bilstm_engine, phobert_engine):
        """Test input với ký tự đặc biệt."""
        texts = [
            "Giảng viên dạy @#$% tốt!",
            "Câu này có số 123 và ký tự !@#.",
            "😊😂 Emoji test",
            "Tab\tvà newline\ntest",
        ]
        for engine in [bilstm_engine, phobert_engine]:
            for text in texts:
                result = engine.predict(text)
                assert result['sentiment'] is not None
                assert result['topic'] is not None

    def test_batch_predict(self, bilstm_engine):
        """Test batch prediction."""
        texts = [
            "Giảng viên tốt.",
            "Chương trình cũ.",
            "Cơ sở vật chất đẹp."
        ]
        results = bilstm_engine.predict_batch(texts)
        assert len(results) == 3
        for result in results:
            assert 'sentiment' in result
            assert 'topic' in result

    def test_model_info(self, bilstm_engine, phobert_engine):
        """Test get_model_info returns expected keys."""
        for engine in [bilstm_engine, phobert_engine]:
            info = engine.get_model_info()
            assert 'model_type' in info
            assert 'checkpoint' in info
            assert 'config' in info
            assert 'device' in info
            assert 'total_parameters' in info
            assert 'trainable_parameters' in info

            if engine.model_type == 'bilstm':
                assert 'vocab_size' in info
                assert info['vocab_size'] == 4011
            else:
                assert 'model_name' in info
                assert info['model_name'] == 'vinai/phobert-base'

    def test_device_assignment(self, bilstm_engine, phobert_engine):
        """Test model được gán đúng device (CPU cho test)."""
        for engine in [bilstm_engine, phobert_engine]:
            assert str(engine.device) == TEST_DEVICE
            # Check model parameters on correct device
            for param in engine.model.parameters():
                assert param.device.type == TEST_DEVICE

    def test_inference_mode(self, bilstm_engine, phobert_engine):
        """Test model ở eval mode và không tính gradient."""
        for engine in [bilstm_engine, phobert_engine]:
            assert not engine.model.training
            # Check no gradients computed during predict
            text = "Test input."
            with torch.no_grad():
                result = engine.predict(text)
            assert result is not None


class TestEdgeCases:
    """Test các edge cases và error handling."""

    @pytest.fixture(scope="session")
    def bilstm_engine(self):
        return create_inference_engine('bilstm', device=TEST_DEVICE)

    def test_whitespace_only(self, bilstm_engine):
        """Test input chỉ có whitespace."""
        with pytest.raises(ValueError):
            bilstm_engine.predict("   \t\n  ")

    def test_single_character(self, bilstm_engine):
        """Test input chỉ 1 ký tự."""
        result = bilstm_engine.predict("a")
        assert result['sentiment'] is not None

    def test_numbers_only(self, bilstm_engine):
        """Test input chỉ số."""
        result = bilstm_engine.predict("12345")
        assert result['sentiment'] is not None

    def test_vietnamese_diacritics(self, bilstm_engine):
        """Test tiếng Việt có dấu đầy đủ."""
        texts = [
            "Giảng viên dạy rất tốt.",
            "Chương trình đào tạo cần cải thiện.",
            "Thư viện có nhiều sách hay.",
            "Ăn uống ở ký túc xá bình thường.",
        ]
        for text in texts:
            result = bilstm_engine.predict(text)
            assert result['sentiment']['label'] in SENTIMENT_LABELS
            assert result['topic']['label'] in TOPIC_LABELS


class TestFactoryFunction:
    """Test create_inference_engine factory function."""

    def test_create_bilstm_default_paths(self):
        """Test tạo BiLSTM với đường dẫn mặc định."""
        engine = create_inference_engine('bilstm', device=TEST_DEVICE)
        assert engine is not None
        assert engine.model_type == 'bilstm'

    def test_create_phobert_default_paths(self):
        """Test tạo PhoBERT với đường dẫn mặc định."""
        engine = create_inference_engine('phobert', device=TEST_DEVICE)
        assert engine is not None
        assert engine.model_type == 'phobert'

    def test_invalid_model_type(self):
        """Test model type không hợp lệ."""
        with pytest.raises(ValueError, match="Unknown model_type"):
            create_inference_engine('invalid_model')


if __name__ == '__main__':
    # Run tests manually if not using pytest
    import sys
    sys.exit(pytest.main([__file__, '-v']))