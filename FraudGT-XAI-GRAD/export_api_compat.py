"""Copy GRAD results for the existing API; only override display metadata.

Does not recompute a graph, predictions, gradients, or use a database.
"""
import argparse
import csv
import json
from pathlib import Path


def export(source, destination, days):
    source=Path(source).resolve();destination=Path(destination).resolve()
    if source==destination or source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ValueError("입력·출력은 서로 포함되지 않는 별도 폴더여야 합니다")
    if destination.exists():
        raise FileExistsError("출력 폴더가 이미 있습니다. 새 이름을 사용하세요")
    complete=json.loads((source/"complete.json").read_text(encoding="utf-8"))
    paths=sorted((source/"individual_json").glob("*.json"))
    assert len(paths)==complete["explanations"] and paths,"생성이 완료된 결과가 아닙니다"
    destination.mkdir(parents=True)
    (destination/"individual_json").mkdir()
    seen=set()
    with (destination/"explanations.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=["transaction_id","model_version","result_json"])
        writer.writeheader()
        for path in paths:
            result=json.loads(path.read_text(encoding="utf-8"))
            tx=result["transaction_id"]
            assert tx not in seen and path.name==tx+".json"
            seen.add(tx)
            assert result["method"]=="GRAD" and result["status"]=="completed"
            assert result["model_version"]==complete["model_version"]
            assert result["graph_snapshot"]["lookback_days"] is None,"원시 null 기간 출력만 변환할 수 있습니다"
            result["graph_snapshot"]["lookback_days"]=days
            text=json.dumps(result,ensure_ascii=False,separators=(",",":"),allow_nan=False)
            (destination/"individual_json"/path.name).write_text(text,encoding="utf-8")
            writer.writerow(dict(transaction_id=tx,model_version=result["model_version"],result_json=text))
    complete.update(api_contract_requires_nullable_lookback_days=False,
        export_lookback_days_override=days,actual_model_fixed_lookback_days=None,
        lookback_override_note="Display metadata only; original strict-past sampler has no fixed day limit. No scores or graph membership changed.",
        database_upload_performed=False)
    (destination/"complete.json").write_text(json.dumps(complete,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"{len(seen)}건 호환 복사 완료: {destination}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--lookback-days",type=int,choices=range(1,31),required=True)
    a=p.parse_args();export(a.input,a.output,a.lookback_days)


if __name__=="__main__":main()
