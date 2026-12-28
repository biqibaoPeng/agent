"""Export the pinned BGE-small Chinese encoder once. Only local, verified inputs."""

import argparse
import hashlib
import shutil
from pathlib import Path

SOURCE = "7999e1d3359715c523056ef9478215996d62a620"
EXPECTED = {
    "model.safetensors": "354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026",
    "config.json": "3853a7979202c348751b753e36f579c41d8da7d36af617d3d907e1fc9b441f2a",
    "tokenizer.json": "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26",
}


def export(source, output):
    for name, expected in EXPECTED.items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Expected pinned {name} at revision {SOURCE}")
    import numpy as np
    import onnxruntime as ort
    import torch
    from tokenizers import Tokenizer
    from transformers import BertModel

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = BertModel.from_pretrained(
                source, local_files_only=True, use_safetensors=True, attn_implementation="eager"
            )

        def forward(self, input_ids, attention_mask):
            hidden = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=torch.zeros_like(input_ids),
                return_dict=False,
            )[0]
            return torch.nn.functional.normalize(hidden[:, 0], p=2, dim=-1)

    encoder = Encoder().eval()
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source / "tokenizer.json", output / "tokenizer.json")
    tok = Tokenizer.from_file(str(output / "tokenizer.json"))
    tok.enable_padding(pad_id=0, pad_token="[PAD]")
    tok.enable_truncation(max_length=512)

    def inputs(texts):
        data = tok.encode_batch(texts)
        return (
            torch.tensor([row.ids for row in data], dtype=torch.long),
            torch.tensor([row.attention_mask for row in data], dtype=torch.long),
        )

    names = ["input_ids", "attention_mask"]
    dynamic = {n: {0: "batch", 1: "tokens"} for n in names}
    model = output / "model.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            encoder,
            inputs(["测试", "数据准备"]),
            str(model),
            opset_version=17,
            input_names=names,
            output_names=["embeddings"],
            dynamic_axes=dynamic | {"embeddings": {0: "batch"}},
            dynamo=False,
        )
        session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        for texts in [
            ["配送时间"],
            ["账户安全", "最近发货需要多久", "退货运费由谁来承担"],
            ["今天" * 350],
        ]:
            tensors = inputs(texts)
            actual = session.run(
                ["embeddings"], dict(zip(names, [v.numpy() for v in tensors], strict=True))
            )[0]
            expected = encoder(*tensors).numpy()
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
            print(
                "verified",
                len(texts),
                tensors[0].shape[-1],
                float(np.max(np.abs(actual - expected))),
            )
    print("onnx sha256", hashlib.sha256(model.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.source, args.output)


if __name__ == "__main__":
    main()
