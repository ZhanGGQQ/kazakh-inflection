"""A small character Transformer that decodes suffix edits, trained without test targets."""
import argparse
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

PAD, BOS, EOS, UNK = range(4)


def examples(file):
    return [line.split("\t") for line in Path("data", file).read_text(encoding="utf8").splitlines()]


def source(lemma, tag):
    return ["@" + t for t in tag.split(";")] + ["|"] + list(lemma[::-1])


def target(lemma, form):
    k = 0
    for a, b in zip(lemma, form):
        if a != b:
            break
        k += 1
    return ["-" + str(len(lemma) - k)] + list(form[k:])


def decode(lemma, actions):
    if not actions or not actions[0].startswith("-") or not actions[0][1:].isdigit():
        return lemma
    cut = int(actions[0][1:])
    return lemma[:max(0, len(lemma)-cut)] + "".join(t for t in actions[1:] if len(t) == 1)


class Editor(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.emb = nn.Embedding(vocab, 64, padding_idx=PAD)
        self.pos = nn.Embedding(100, 64)
        self.net = nn.Transformer(d_model=64, nhead=4, num_encoder_layers=2,
                                  num_decoder_layers=2, dim_feedforward=128,
                                  dropout=0.1, batch_first=True)
        self.out = nn.Linear(64, vocab)

    def embed(self, ids):
        return self.emb(ids) + self.pos(torch.arange(ids.shape[1]))

    def encode(self, x):
        return self.net.encoder(self.embed(x), src_key_padding_mask=x.eq(PAD))

    def predict(self, encoded, x, y):
        mask = torch.ones(y.size(1), y.size(1), dtype=torch.bool).triu(1)
        return self.out(self.net.decoder(self.embed(y), encoded, tgt_mask=mask,
                                         memory_key_padding_mask=x.eq(PAD)))


def train(seed):
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    rows = examples("kaz_large.train")
    src = [source(l, t) for l, w, t in rows]
    dst = [target(l, w) for l, w, t in rows]
    words = ["<pad>", "<bos>", "<eos>", "<unk>"] + sorted({c for s in src + dst for c in s})
    vocab = {w: i for i, w in enumerate(words)}

    def tensor(seq):
        return torch.tensor([vocab.get(c, UNK) for c in seq])

    xs = [tensor(s) for s in src]
    ys = [tensor(["<bos>"] + s + ["<eos>"]) for s in dst]
    net = Editor(len(words))
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 30, eta_min=0.0002)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)
    dev = examples("kaz.dev")

    @torch.no_grad()
    def generate(items):
        net.eval()
        predictions = []
        for start in range(0, len(items), 128):
            part = items[start:start + 128]
            x = pad_sequence([tensor(source(r[0], r[-1])) for r in part], batch_first=True)
            memory = net.encode(x)
            y = torch.full((len(part), 1), BOS)
            for _ in range(max(map(len, dst)) + 1):
                logits = net.predict(memory, x, y)[:, -1]
                y = torch.cat([y, logits.argmax(1, keepdim=True)], 1)
                if y.eq(EOS).any(1).all():
                    break
            for r, ids in zip(part, y[:, 1:].tolist()):
                end = ids.index(EOS) if EOS in ids else len(ids)
                predictions.append(decode(r[0], [words[i] for i in ids[:end]]))
        return predictions

    best, history = -1, []
    for epoch in range(1, 31):
        net.train()
        total = 0
        for indices in torch.randperm(len(rows)).split(128):
            x, y = [pad_sequence([seq[i] for i in indices.tolist()], batch_first=True)
                    for seq in (xs, ys)]
            opt.zero_grad()
            pred = net.predict(net.encode(x), x, y[:, :-1])
            loss = loss_fn(pred.transpose(1, 2), y[:, 1:])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
            total += loss.item() * len(indices)
        schedule.step()
        acc = sum(w == r[1] for w, r in zip(generate(dev), dev)) / len(dev)
        history.append(dict(epoch=epoch, loss=total/len(rows), dev=acc))
        print(seed, epoch, round(acc, 4), flush=True)
        if acc > best:
            best = acc
            state = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    result = {"version": torch.__version__, "seed": seed, "history": history,
              "test": generate(examples("kaz.test"))}
    Path("results").mkdir(exist_ok=True)
    Path(f"results/neural_{seed}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                  encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    for seed in p.parse_args().seeds:
        train(seed)
