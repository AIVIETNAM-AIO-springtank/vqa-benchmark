"""The four VQA models. All share forward(images_uint8, text) -> logits."""
import timm
import torch
import torch.nn as nn
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD, resolve_model_data_config
from torch.nn.utils.rnn import pack_padded_sequence

from src import config
from src.text import PAD

MODEL_NAMES = ("mlp", "cnn_lstm", "vit_bert", "vit_bert_attn")
MODES = ("full", "question_only", "image_only")


class Normalize(nn.Module):
    """uint8 image -> normalized float image, with the statistics of its encoder."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        return (x.float() / 255 - self.mean) / self.std


def timm_encoder(name: str, pretrained: bool):
    encoder = timm.create_model(name, pretrained=pretrained, num_classes=0)
    cfg = resolve_model_data_config(encoder)
    return encoder, Normalize(cfg["mean"], cfg["std"])


def bert_encoder(pretrained: bool):
    from transformers import BertConfig, BertModel

    if pretrained:
        return BertModel.from_pretrained(config.BERT_NAME, add_pooling_layer=False)
    return BertModel(BertConfig(), add_pooling_layer=False)


class FusionHead(nn.Module):
    """Concat -> bottleneck -> classifier, the same for the three deep models."""

    def __init__(self, num_classes: int, dim: int = config.HIDDEN_DIM):
        super().__init__()
        self.bottleneck = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU(), nn.Dropout(0.5))
        self.classifier = nn.Linear(dim, num_classes)

    def forward(self, image, question):
        return self.classifier(self.bottleneck(torch.cat([image, question], dim=1)))


class VQAModel(nn.Module):
    encoder_names: tuple = ()

    def __init__(self, mode: str = "full"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"unknown mode: {mode}")
        self.mode = mode

    def mask_inputs(self, image, question):
        """Ablation: replace one branch by zeros."""
        if self.mode == "question_only":
            image = torch.zeros_like(image)
        elif self.mode == "image_only":
            question = torch.zeros_like(question)
        return image, question

    def param_groups(self, head_lr: float, encoder_lr: float):
        groups = {"head": [], "encoder": []}
        for name, p in self.named_parameters():
            if p.requires_grad:
                key = "encoder" if name.split(".")[0] in self.encoder_names else "head"
                groups[key].append(p)
        out = [{"params": groups["head"], "lr": head_lr}]
        if groups["encoder"]:
            out.append({"params": groups["encoder"], "lr": encoder_lr})
        return out


class MLP(VQAModel):
    def __init__(self, num_classes, text_dim, mode="full", pretrained=True):
        super().__init__(mode)
        self.normalize = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)
        in_dim = 3 * config.IMG_SIZE ** 2 + text_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, images, text):
        v, q = self.mask_inputs(self.normalize(images).flatten(1), text["tfidf"])
        return self.net(torch.cat([v, q], dim=1))


class CNNLSTM(VQAModel):
    def __init__(self, num_classes, text_dim, mode="full", pretrained=True):
        super().__init__(mode)
        self.cnn, self.normalize = timm_encoder(config.RESNET_NAME, pretrained)
        self.cnn.requires_grad_(False)
        self.img_project = nn.Linear(self.cnn.num_features, config.HIDDEN_DIM)
        self.embedding = nn.Embedding(text_dim, 128, padding_idx=PAD)
        self.lstm = nn.LSTM(128, config.HIDDEN_DIM // 2, num_layers=2, batch_first=True,
                            bidirectional=True, dropout=0.2)
        self.head = FusionHead(num_classes)

    def train(self, mode: bool = True):
        super().train(mode)
        self.cnn.eval()  # frozen: keep BatchNorm statistics fixed
        return self

    def encode_question(self, text):
        packed = pack_padded_sequence(self.embedding(text["ids"]), text["lengths"].cpu(),
                                      batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        return torch.cat([h[-2], h[-1]], dim=1)  # last layer, both directions, no padding

    def forward(self, images, text):
        with torch.no_grad():
            v = self.cnn(self.normalize(images))
        v, q = self.mask_inputs(self.img_project(v), self.encode_question(text))
        return self.head(v, q)


class ViTBERT(VQAModel):
    encoder_names = ("vit", "bert")

    def __init__(self, num_classes, text_dim=None, mode="full", pretrained=True):
        super().__init__(mode)
        self.vit, self.normalize = timm_encoder(config.VIT_NAME, pretrained)
        self.bert = bert_encoder(pretrained)
        self.img_project = nn.Linear(self.vit.num_features, config.HIDDEN_DIM)
        self.text_project = nn.Linear(self.bert.config.hidden_size, config.HIDDEN_DIM)
        self.head = FusionHead(num_classes)

    def encode_question(self, text):
        return self.bert(input_ids=text["ids"], attention_mask=text["mask"]).last_hidden_state[:, 0]

    def forward(self, images, text):
        v = self.img_project(self.vit(self.normalize(images)))
        q = self.text_project(self.encode_question(text))
        return self.head(*self.mask_inputs(v, q))


class GatedTanh(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)
        self.gate = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return torch.tanh(self.fc(x)) * torch.sigmoid(self.gate(x))


class TopDownAttention(nn.Module):
    """The question decides which image patches to look at."""

    def __init__(self, dim):
        super().__init__()
        self.fc = GatedTanh(2 * dim, dim)
        self.score = nn.Linear(dim, 1)

    def forward(self, patches, question):
        q = question.unsqueeze(1).expand(-1, patches.size(1), -1)
        logits = self.score(self.fc(torch.cat([patches, q], dim=2))).squeeze(2)
        alpha = logits.softmax(dim=1)
        return (alpha.unsqueeze(2) * patches).sum(dim=1), alpha


class ViTBERTAttention(ViTBERT):
    def __init__(self, num_classes, text_dim=None, mode="full", pretrained=True):
        super().__init__(num_classes, text_dim, mode, pretrained)
        self.img_project = GatedTanh(self.vit.num_features, config.HIDDEN_DIM)
        self.text_project = GatedTanh(self.bert.config.hidden_size, config.HIDDEN_DIM)
        self.attention = TopDownAttention(config.HIDDEN_DIM)

    def forward(self, images, text, return_attention=False):
        tokens = self.vit.forward_features(self.normalize(images))
        patches = self.img_project(tokens[:, self.vit.num_prefix_tokens:])
        question = self.text_project(self.encode_question(text))
        patches, question = self.mask_inputs(patches, question)
        v, alpha = self.attention(patches, question)
        logits = self.head(v, question)
        return (logits, alpha) if return_attention else logits


CLASSES = {"mlp": MLP, "cnn_lstm": CNNLSTM, "vit_bert": ViTBERT, "vit_bert_attn": ViTBERTAttention}


def build_model(name: str, num_classes: int, text_dim: int, mode: str = "full",
                pretrained: bool = True) -> VQAModel:
    return CLASSES[name](num_classes, text_dim, mode=mode, pretrained=pretrained)


def build_optimizer(name: str, model: VQAModel) -> torch.optim.Optimizer:
    if name == "mlp":
        return torch.optim.Adam(model.param_groups(3e-5, 0), lr=3e-5)
    if name == "cnn_lstm":
        return torch.optim.Adam(model.param_groups(1e-3, 0), lr=1e-3)
    return torch.optim.AdamW(model.param_groups(1e-3, 2e-5), weight_decay=0.01)
