"""Frozen detection model, trainable typology-only context attention.

Original notebook modules/checkpoint are read-only. Train/Val choose a type
readout; Test is evaluated only after selection. No DB writes or GRAD changes.
"""
import argparse
import copy
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/"source/src"))
from multi_fraudgt.cli import _implementation
from multi_fraudgt.data import PreparedData, TYPE_NAMES, prepare_data, file_sha256
from multi_fraudgt.evaluation import typology_metrics
from multi_fraudgt.model import MultiFraudGT
from multi_fraudgt.sampling import GraphSampler
from multi_fraudgt.training import load_modules, _module_hash


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def save_torch(path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def open_original(args):
    manifest = read(ROOT/"bundle/model/inference_manifest.json")
    assert _implementation() == manifest["identity"]["implementation_sha256"]
    path = ROOT/"bundle"/manifest["weights"]["path"]
    assert file_sha256(path) == manifest["weights"]["sha256"]
    model = MultiFraudGT().to(args.device)
    load_modules(model, torch.load(path, map_location=args.device, weights_only=True))
    model.eval().requires_grad_(False)
    if args.prepared_cache:
        data = PreparedData(args.prepared_cache)
    elif (ROOT/"prepared_cache.json").exists():
        data = PreparedData(read(ROOT/"prepared_cache.json")["path"])
    else:
        print("원본 CSV로 strict-past 전처리 캐시 준비 중", flush=True)
        data = prepare_data(args.csv, args.features/"native_data", source_timezone=manifest["source_timezone"])
    assert data.snapshot_features == read(ROOT/"bundle/data/context_features.json")
    return model, data, manifest


@torch.no_grad()
def extract_features(model, cpu_batch, device):
    """Original forward, captured final edge states; labels never enter features.

    Context tokens: edge hidden64 + endpoint-role flags4 + relation one-hot2.
    Repeated occurrences of one transaction within a relation are deduplicated
    only for the new readout, after the original GNN forward is complete.
    """
    captured = {}
    hook = model.encoder.layers[-1].register_forward_hook(lambda module, inputs, output: captured.update(edges=output[1]))
    try:
        batch = cpu_batch.to(device)
        query = model.encoder(batch)
        binary = model.detect(query)
        base_type = model.classify_type(query)
    finally:
        hook.remove()
    pointers = cpu_batch.node_ptr.numpy()
    target_source, target_destination = cpu_batch.edge_index[0][:, cpu_batch.target_index].numpy()
    target_ids = cpu_batch.edge_ids[0][cpu_batch.target_index].numpy()
    arrays, owners_list = [], []
    for relation in range(2):
        source, destination = cpu_batch.edge_index[relation].numpy()
        ids = cpu_batch.edge_ids[relation].numpy()
        owners = np.searchsorted(pointers[1:], source, side="right")
        keep = np.flatnonzero(ids != target_ids[owners])
        if not len(keep):
            continue
        _, unique = np.unique(np.column_stack((owners[keep], ids[keep])), axis=0, return_index=True)
        keep = keep[np.sort(unique)]
        owner = owners[keep]
        role = np.column_stack((source[keep] == target_source[owner], source[keep] == target_destination[owner],
                                destination[keep] == target_source[owner], destination[keep] == target_destination[owner])).astype(np.float32)
        kind = np.zeros((len(keep), 2), dtype=np.float32)
        kind[:, relation] = 1
        hidden = captured["edges"][relation][torch.as_tensor(keep, device=device)].float().cpu().numpy()
        arrays.append(np.concatenate((hidden, role, kind), axis=1))
        owners_list.append(owner)
    if arrays:
        owners = np.concatenate(owners_list)
        order = np.argsort(owners, kind="stable")
        context = np.concatenate(arrays)[order].astype("<f4", copy=False)
        counts = np.bincount(owners, minlength=len(query))
    else:
        context = np.empty((0, 70), dtype="<f4")
        counts = np.zeros(len(query), dtype=np.int64)
    ptr = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    return dict(query=query.float().cpu().numpy(), context=context, ptr=ptr,
                binary_logits=binary.float().cpu().numpy(), base_logits=base_type.float().cpu().numpy())


def feature_identity(manifest, positions, split):
    return dict(model_sha256=manifest["weights"]["sha256"], implementation=_implementation(),
        context_features=manifest["identity"]["context_features_sha256"], split=split,
        positions_sha256=hashlib.sha256(np.asarray(positions, dtype="<i8").tobytes()).hexdigest(),
        seed=manifest["seed"], sampling_round=0, fanout=manifest["fanout"], precision="fp32", deterministic=True,
        feature_version=hashlib.sha256(inspect.getsource(extract_features).encode()).hexdigest())


def cached_features(model, data, manifest, positions, split, args):
    identity = feature_identity(manifest, positions, split)
    folder = args.features/(split+"-"+digest(identity)[:12])
    folder.mkdir(parents=True, exist_ok=True)
    n = len(positions)
    if (folder/"complete.json").exists():
        assert read(folder/"complete.json")["identity"] == identity
        return FeatureDataset(folder)
    shapes = dict(query=(n, 192), base_logits=(n, 17), binary_logits=(n,), ptr=(n+1,))
    resume = (folder/"progress.json").exists()
    arrays = {}
    for name, shape in shapes.items():
        arrays[name] = np.lib.format.open_memmap(folder/(name+".npy"), mode="r+" if resume else "w+",
            dtype="<i8" if name == "ptr" else "<f4", shape=shape)
    if resume:
        progress = read(folder/"progress.json")
        assert progress["identity"] == identity
        start, tokens = progress["rows"], progress["tokens"]
    else:
        np.save(folder/"positions.npy", positions)
        np.save(folder/"labels.npy", np.asarray(data.type_id[positions], dtype=np.int64))
        arrays["ptr"][0] = 0
        start = tokens = 0
        save(folder/"progress.json", dict(identity=identity, rows=0, tokens=0))
    sampler = GraphSampler(data.snapshot(split), manifest["fanout"], backend="numpy")
    began = time.monotonic()
    raw = folder/"context.f32"
    assert raw.resolve().is_relative_to(args.features.resolve())
    with raw.open("r+b" if raw.exists() else "w+b") as stream:
        stream.truncate(tokens*70*4)  # generated cache only; discard an interrupted uncommitted tail
        stream.seek(0, 2)
        for first in range(start, n, args.extract_batch):
            last = min(first+args.extract_batch, n)
            batch = sampler.sample(positions[first:last], manifest["seed"], sampling_round=0)
            features = extract_features(model, batch, args.device)
            for name in ("query", "binary_logits", "base_logits"):
                assert np.isfinite(features[name]).all()
                arrays[name][first:last] = features[name]
            assert np.isfinite(features["context"]).all()
            stream.write(features["context"].tobytes())
            arrays["ptr"][first+1:last+1] = tokens+features["ptr"][1:]
            tokens += len(features["context"])
            stream.flush()
            for array in arrays.values():
                array.flush()
            save(folder/"progress.json", dict(identity=identity, rows=last, tokens=tokens))
            if (first-start)//args.extract_batch % 16 == 0 or last == n:
                print(f"고정 특징 추출 {split}: {last:,}/{n:,}, {time.monotonic()-began:.0f}초", flush=True)
    save(folder/"complete.json", dict(identity=identity, rows=n, tokens=tokens, label_used_as_feature=False))
    return FeatureDataset(folder)


class FeatureDataset(Dataset):
    def __init__(self, folder):
        self.folder = Path(folder)
        self.info = read(self.folder/"complete.json")
        for name in ("query", "base_logits", "binary_logits", "ptr", "positions", "labels"):
            setattr(self, name, np.load(self.folder/(name+".npy"), mmap_mode="r"))
        size = self.info["tokens"]
        self.context = np.memmap(self.folder/"context.f32", mode="r", dtype="<f4", shape=(size,70)) if size else np.empty((0,70),dtype=np.float32)

    def __len__(self):
        return len(self.query)

    def __getitem__(self, index):
        context = np.asarray(self.context[self.ptr[index]:self.ptr[index+1]])
        return self.query[index], context, int(self.labels[index])


def collate(samples):
    query, context, labels = zip(*samples)
    sizes = np.asarray([len(x) for x in context])
    return (torch.from_numpy(np.stack(query)),
            torch.from_numpy(np.concatenate(context) if sizes.sum() else np.empty((0,70),dtype=np.float32)),
            torch.from_numpy(np.repeat(np.arange(len(samples)), sizes)),
            torch.as_tensor(labels, dtype=torch.long))


class TypeReadout(nn.Module):
    def __init__(self, original_head, variant, dropout=.2):
        super().__init__()
        self.variant = variant
        if variant == "target_only":
            self.classifier = copy.deepcopy(original_head).requires_grad_(True)
            return
        self.norm = nn.LayerNorm(64)
        self.feature = nn.Linear(70, 64)
        self.value = nn.Linear(64, 64)
        self.classifier = nn.Sequential(nn.Linear(256,192), nn.Dropout(dropout), nn.ReLU(), nn.Linear(192,17))
        with torch.no_grad():
            self.classifier[0].weight.zero_()
            self.classifier[0].weight[:,:192].copy_(original_head[0].weight)
            self.classifier[0].bias.copy_(original_head[0].bias)
            self.classifier[3].load_state_dict(original_head[3].state_dict())
        if variant == "attention":
            self.query = nn.Linear(192,64)
            self.key = nn.Linear(64,64)

    def forward(self, query, context, owners):
        if self.variant == "target_only":
            return self.classifier(query)
        n = len(query)
        if len(context):
            features = torch.cat((self.norm(context[:,:64]), context[:,64:]), dim=1)
            features = F.gelu(self.feature(features))
            values = self.value(features).reshape(-1,4,16)
            if self.variant == "attention":
                q = self.query(query).reshape(-1,4,16)
                k = self.key(features).reshape(-1,4,16)
                logits = (q[owners]*k).sum(dim=-1)/4
                indices = owners[:,None].expand(-1,4)
                maxima = logits.new_full((n,4), -torch.inf)
                maxima.scatter_reduce_(0, indices, logits.detach(), reduce="amax", include_self=True)
                weights = (logits-maxima[owners]).exp()
                den = weights.new_zeros((n,4)).scatter_add_(0,indices,weights)
                weights = weights/den[owners].clamp_min(torch.finfo(weights.dtype).tiny)
            else:
                counts = torch.bincount(owners, minlength=n).clamp_min(1)
                weights = (1/counts[owners].float())[:,None].expand(-1,4)
            pooled = values.new_zeros((n,4,16))
            pooled.index_add_(0, owners, weights[:,:,None]*values)
            pooled = pooled.reshape(n,64)
        else:
            pooled = query.new_zeros((n,64))
        return self.classifier(torch.cat((query,pooled),dim=1))


@torch.no_grad()
def evaluate(head, dataset, args, threshold=.5):
    if head is None:
        predictions = np.asarray(dataset.base_logits).argmax(axis=1)
    else:
        head.eval()
        predictions = []
        for batch in DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate, num_workers=0):
            q, context, owners, _ = batch
            out = head(q.to(args.device), context.to(args.device), owners.to(args.device))
            assert torch.isfinite(out).all()
            predictions.extend(out.argmax(dim=1).cpu().tolist())
        predictions = np.asarray(predictions, dtype=np.int64)
    labels = np.asarray(dataset.labels)
    positive = labels >= 0
    scores = torch.from_numpy(np.asarray(dataset.binary_logits).copy()).sigmoid().numpy()
    selected = np.where(scores > threshold, predictions, -1)
    return dict(typology=typology_metrics(labels[positive], predictions[positive], TYPE_NAMES),
                end_to_end_on_evaluated_targets=typology_metrics(labels, selected, TYPE_NAMES),
                evaluated_targets=len(dataset), true_laundering=int(positive.sum()),
                fraud_scores_unchanged=True), predictions


def training_identity(args, manifest):
    return dict(model_sha256=manifest["weights"]["sha256"], seed=args.seed, epochs=args.epochs,
        patience=args.patience, batch_size=args.batch_size, lr=args.lr, weight_decay=1e-5,
        loss="weighted CE, original inverse-sqrt Train class frequencies", dropout=.2,
        selection="maximum full-Val positive-target macro F1; original baseline included",
        train_sampler_round=0, train_data="all 6764 actual positive Train targets, normal and abnormal context",
        native_implementation=_implementation(), readout_source=hashlib.sha256(inspect.getsource(TypeReadout).encode()).hexdigest(),
        original_backbone_and_both_heads_frozen=True)


def train_variant(variant, original, train, validation, args, identity, class_weights):
    folder = args.run_dir/variant
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/"complete.json").exists():
        completed = read(folder/"complete.json")
        assert completed["identity"] == identity
        return completed
    torch.manual_seed(args.seed)
    head = TypeReadout(original.type_head,variant).to(args.device)
    optimizer = torch.optim.AdamW(head.parameters(),lr=args.lr,weight_decay=1e-5)
    weights = torch.as_tensor(class_weights,device=args.device,dtype=torch.float32)
    epoch, best, patience, history = 0, -1., 0, []
    if (folder/"last.pt").exists():
        state = torch.load(folder/"last.pt",map_location=args.device,weights_only=True)
        assert state["identity"] == identity
        head.load_state_dict(state["head"]);optimizer.load_state_dict(state["optimizer"])
        epoch,best,patience,history = state["epoch"],state["best"],state["patience"],state["history"]
    began = time.monotonic()
    while epoch < args.epochs and patience < args.patience:
        torch.manual_seed(args.seed+epoch)
        loader = DataLoader(train,batch_size=args.batch_size,shuffle=True,collate_fn=collate,num_workers=0,
                            generator=torch.Generator().manual_seed(args.seed+epoch))
        head.train()
        total_loss = count = 0
        for q,context,owners,labels in loader:
            assert (labels>=0).all()
            optimizer.zero_grad(set_to_none=True)
            out = head(q.to(args.device),context.to(args.device),owners.to(args.device))
            loss = F.cross_entropy(out,labels.to(args.device),weight=weights)
            assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
            optimizer.step()
            total_loss += float(loss.detach())*len(q);count += len(q)
        metrics,_ = evaluate(head,validation,args)
        score = metrics["typology"]["macro_f1_fixed"]
        improved = score > best
        epoch += 1
        if improved:
            best = score;patience = 0
            save_torch(folder/"best.pt",dict(variant=variant,head=head.state_dict(),identity=identity,epoch=epoch))
            save(folder/"best_val.json",metrics)
        else:
            patience += 1
        history.append(dict(epoch=epoch,train_loss=total_loss/count,val_macro_f1=score,
                            val_accuracy=metrics["typology"]["accuracy"]))
        save_torch(folder/"last.pt",dict(head=head.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,
                    best=best,patience=patience,history=history,identity=identity))
        save(folder/"history.json",history)
        print(f"{variant} {epoch}/{args.epochs}: Val Macro-F1 {score:.4f}, 최고 {best:.4f}, {time.monotonic()-began:.0f}초",flush=True)
    state = torch.load(folder/"best.pt",map_location=args.device,weights_only=True)
    result = dict(identity=identity,variant=variant,val_macro_f1=best,best_epoch=state["epoch"],epochs_completed=epoch)
    save(folder/"complete.json",result)
    return result


def invariance_check(original,data,manifest,args):
    before = _module_hash(original.encoder,original.binary_head,original.type_head)
    start,stop = data.bounds["val"]
    positions = np.unique(np.concatenate((np.arange(start,start+4),start+np.flatnonzero(data.binary[start:stop])[:4])))
    batch = GraphSampler(data.snapshot("val"),manifest["fanout"],backend="numpy").sample(positions,manifest["seed"])
    with torch.no_grad():
        native = original.encoder(batch.to(args.device))
        binary = original.detect(native).cpu()
        types = original.classify_type(native).cpu()
        features = extract_features(original,batch,args.device)
        torch.testing.assert_close(torch.from_numpy(features["query"]),native.cpu(),rtol=0,atol=0)
        torch.testing.assert_close(torch.from_numpy(features["binary_logits"]),binary,rtol=0,atol=0)
        for variant in ("target_only","mean_pool","attention"):
            head=TypeReadout(original.type_head,variant).to(args.device).eval()
            q=torch.from_numpy(features["query"]).to(args.device)
            context=torch.from_numpy(features["context"]).to(args.device)
            owners=torch.repeat_interleave(torch.arange(len(q)),torch.from_numpy(np.diff(features["ptr"]))).to(args.device)
            torch.testing.assert_close(head(q,context,owners).cpu(),types,atol=1e-5,rtol=1e-5)
            # A real type-head optimizer step cannot update any original parameter.
            head.train();opt=torch.optim.AdamW(head.parameters(),lr=.001)
            with torch.enable_grad():
                out=head(q,context,owners);F.cross_entropy(out,torch.arange(len(q),device=args.device)%17).backward();opt.step()
            assert all(param.grad is None and not param.requires_grad for param in original.parameters())
    assert _module_hash(original.encoder,original.binary_head,original.type_head)==before
    with torch.no_grad():
        torch.testing.assert_close(original.detect(original.encoder(batch.to(args.device))).cpu(),binary,rtol=0,atol=0)
    return dict(cases=len(positions),captured_target_embeddings_bitwise_equal=True,
        detection_logits_before_after_bitwise_equal=True,all_original_modules_hash_unchanged=True,
        new_heads_initialized_to_original_type_predictions=True,real_optimizer_steps_only_on_new_heads=True)


def positive_positions(data,split):
    start,stop=data.bounds[split]
    return start+np.flatnonzero(data.binary[start:stop]==1)


def train(original,data,manifest,args):
    args.run_dir.mkdir(parents=True,exist_ok=True)
    identity=training_identity(args,manifest)
    if (args.run_dir/"protocol.json").exists():
        assert read(args.run_dir/"protocol.json")==identity, "설정이 다른 실험입니다. 새 run-dir을 지정하세요."
    else:
        save(args.run_dir/"protocol.json",identity)
    before=_module_hash(original.encoder,original.binary_head,original.type_head)
    checks=invariance_check(original,data,manifest,args)
    save(args.run_dir/"invariance_checks.json",checks)
    train_set=cached_features(original,data,manifest,positive_positions(data,"train"),"train",args)
    val_set=cached_features(original,data,manifest,positive_positions(data,"val"),"val",args)
    assert len(train_set)==6764 and len(val_set)==1412
    baseline,_=evaluate(None,val_set,args)
    save(args.run_dir/"saved_baseline_val.json",baseline)
    candidates=[dict(variant="saved_baseline",val_macro_f1=baseline["typology"]["macro_f1_fixed"])]
    counts=np.asarray(data.split_manifest["splits"]["train"]["type_counts"],dtype=np.float64)
    weights=1/np.sqrt(counts);weights/=weights.mean()
    for variant in ("target_only","mean_pool","attention"):
        candidates.append(train_variant(variant,original,train_set,val_set,args,identity,weights))
        assert _module_hash(original.encoder,original.binary_head,original.type_head)==before
    winner=max(candidates,key=lambda row:row["val_macro_f1"])
    selection=dict(identity=identity,candidates=candidates,winner=winner["variant"],
        winner_val_macro_f1=winner["val_macro_f1"],original_modules_hash=before,
        selected_without_test=True,original_checkpoint_sha256=manifest["weights"]["sha256"])
    if winner["variant"]!="saved_baseline":
        selection["selected_head_sha256"]=file_sha256(args.run_dir/winner["variant"]/"best.pt")
    save(args.run_dir/"selection.json",selection)
    print("Val 기준 선택:",winner["variant"],winner["val_macro_f1"],flush=True)


def test(original,data,manifest,args):
    selection=read(args.run_dir/"selection.json")
    assert selection["identity"]==training_identity(args,manifest)
    selection_hash=digest(selection)
    output=args.run_dir/"test_metrics.json"
    if output.exists():
        previous=read(output)
        assert previous["selection_sha256"]==selection_hash,"Test 평가 후 선택을 바꿀 수 없습니다."
        print("이미 완료한 최종 Test 결과:",output,flush=True)
        return
    positions=positive_positions(data,"test")
    # Add only already archived false alarms; never select methods using their labels.
    import pyarrow.parquet as pq
    false_ids=[]
    for path in sorted((ROOT/"bundle/evaluation/test").glob("*.parquet")):
        t=pq.read_table(path,columns=["transaction_id","is_alert","true_binary"])
        mask=t["is_alert"].to_numpy() & (t["true_binary"].to_numpy()==0)
        false_ids.extend(t["transaction_id"].filter(mask).to_pylist())
    if false_ids:
        positions=np.union1d(positions,data.positions_for_ids(false_ids))
    dataset=cached_features(original,data,manifest,positions,"test",args)
    head=None
    if selection["winner"]!="saved_baseline":
        path=args.run_dir/selection["winner"]/"best.pt"
        assert file_sha256(path)==selection["selected_head_sha256"]
        state=torch.load(path,map_location=args.device,weights_only=True)
        head=TypeReadout(original.type_head,state["variant"]).to(args.device)
        head.load_state_dict(state["head"])
    selected,pred=evaluate(head,dataset,args,manifest["binary_threshold"])
    baseline,_=evaluate(None,dataset,args,manifest["binary_threshold"])
    assert _module_hash(original.encoder,original.binary_head,original.type_head)==selection["original_modules_hash"]
    save(output,dict(selection_sha256=selection_hash,winner=selection["winner"],selected=selected,
        frozen_original=baseline,original_modules_unchanged=True,test_used_for_selection=False,
        scope="all actual-positive Test targets plus archived false alarms; no full detection rerun",
        database_or_api_updated=False))
    np.savez_compressed(args.run_dir/"test_type_predictions.npz",positions=positions,predicted_type=pred,
                        true_type=np.asarray(dataset.labels),frozen_binary_logits=np.asarray(dataset.binary_logits))
    print("최종 Test Macro-F1:",selected["typology"]["macro_f1_fixed"],"정확도:",selected["typology"]["accuracy"],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["check","train","test","run"])
    parser.add_argument("--csv",type=Path,default=ROOT.parent/"SAML-D.csv")
    parser.add_argument("--prepared-cache",type=Path)
    parser.add_argument("--features",type=Path,default=ROOT/"type_attention_features")
    parser.add_argument("--run-dir",type=Path,default=ROOT/"type_attention_runs/type-attention-v1")
    parser.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    parser.add_argument("--epochs",type=int,default=30)
    parser.add_argument("--patience",type=int,default=5)
    parser.add_argument("--batch-size",type=int,default=64)
    parser.add_argument("--extract-batch",type=int,default=16)
    parser.add_argument("--lr",type=float,default=.001)
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    if min(args.epochs,args.patience,args.batch_size,args.extract_batch)<1 or args.lr<=0:
        parser.error("epochs/patience/batch는 양수여야 합니다")
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA를 사용할 수 없습니다. fraudgt-original 환경을 확인하세요")
    args.device=torch.device(args.device)
    args.features=args.features.resolve();args.run_dir=args.run_dir.resolve()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    original,data,manifest=open_original(args)
    try:
        if args.action=="check":
            save(args.run_dir/"invariance_checks.json",invariance_check(original,data,manifest,args))
            print("탐지 동결·attention 연결 검사 통과",flush=True)
        if args.action in ("train","run"):
            train(original,data,manifest,args)
        if args.action in ("test","run"):
            test(original,data,manifest,args)
    finally:
        data.close()


if __name__=="__main__":
    main()
