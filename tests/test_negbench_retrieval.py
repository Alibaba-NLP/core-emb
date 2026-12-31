from unittest.mock import Mock

import pytest
import torch

from tasks.negbench import NegbenchDataset


@pytest.mark.parametrize("size, expected", [(2, 1.0), (6, 0.5)])
def test_coco_neg_recall_at_five(size, expected):
    dataset = NegbenchDataset.__new__(NegbenchDataset)
    dataset.results = {}
    dataset.prediction_dict = {}
    dataset.data_dict = {"coco_neg": [
        {"img_path": str(i), "img_id": i + 10, "captions": ["a", "b"] if i == 0 else []}
        for i in range(size)
    ]}
    dataset.img_batch_emb = Mock(return_value=torch.arange(size).float().reshape(-1, 1))
    dataset.text_batch_emb = Mock(return_value=torch.tensor([[1.0], [-1.0]]))

    dataset.eval_coco_neg("test", [], "coco_neg")
    assert dataset.results["coco_neg"]["score"] == expected
    assert dataset.prediction_dict["coco_neg"][1]["acc"] == 1
