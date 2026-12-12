"""Audit every pinned official record without training or changing any labels."""

from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path

from PIL import Image
import pyarrow.parquet as pq
import torch


def main():
    root = Path("artifacts/official_dataset")
    output = root / "audit.json"
    if output.exists():
        raise FileExistsError("Preserve the existing official audit before rerunning")
    metadata = json.loads(Path("artifacts/dataset_metadata/official_info.json").read_text())
    info = metadata["dataset_info"]["default"]
    names = info["features"]["label"]["names"]
    hub = json.loads(Path("artifacts/dataset_metadata/official_hub.json").read_text())
    counts, modes, dimensions = Counter(), Counter(), Counter()
    byte_seen, pixel_seen, samples = {}, {}, {}
    byte_duplicates, pixel_duplicates, conflicting_labels, failures, files = [], [], [], [], []
    rows = 0
    for path in sorted(root.glob("train-*.parquet")):
        file = pq.ParquetFile(path)
        schema = json.loads(file.schema_arrow.metadata[b"huggingface"])
        assert schema["info"]["features"]["label"]["names"] == names
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8*1024*1024), b""):
                hasher.update(block)
        files.append({"name":path.name,"bytes":path.stat().st_size,"sha256":hasher.hexdigest(),
                      "rows":file.metadata.num_rows})
        offset = 0
        for batch in file.iter_batches(batch_size=128):
            for record in batch.to_pylist():
                label = record["label"]
                location = {"file":path.name,"row":offset,"label":label}
                offset += 1
                rows += 1
                if type(label) is not int or not 0 <= label < len(names):
                    failures.append({**location,"error":"invalid class index"})
                    continue
                counts[label] += 1
                try:
                    data = record["image"]["bytes"]
                    digest = hashlib.sha256(data).hexdigest()
                    if digest in byte_seen:
                        byte_duplicates.append({"first":byte_seen[digest],"duplicate":location})
                    else:
                        byte_seen[digest] = location
                    with Image.open(BytesIO(data)) as image:
                        image.load()  # Decode all pixels, not just the file header.
                        modes[image.mode] += 1
                        dimensions[str(image.size)] += 1
                        rgb = image.convert("RGB")
                        pixels = hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
                        if pixels in pixel_seen:
                            pair = {"first":pixel_seen[pixels],"duplicate":location}
                            pixel_duplicates.append(pair)
                            if pixel_seen[pixels]["label"] != label:
                                conflicting_labels.append(pair)
                        else:
                            pixel_seen[pixels] = location
                        if label not in samples:
                            resized = rgb.resize((128,128),Image.Resampling.BILINEAR)
                            tensor = torch.frombuffer(bytearray(resized.tobytes()),dtype=torch.uint8)
                            tensor = tensor.reshape(128,128,3).permute(2,0,1).float()/255
                            samples[label] = (tensor, {**location,"source_sha256":digest})
                            if label == 4:
                                (root / "background_example.bin").write_bytes(data)
                except Exception as error:
                    failures.append({**location,"error":str(error)})
            if rows % 4096 == 0:
                print('Audited',rows,'records',flush=True)
    report = {"dataset":"DScomp380/plant_village","revision":hub["sha"],"files":files,
              "feature_schema":info["features"],"class_names":names,"rows":rows,
              "class_counts":{name:counts[i] for i,name in enumerate(names)},
              "decoded_images":sum(modes.values()),"source_modes":dict(modes),"source_sizes":dict(dimensions),
              "failures":failures,"byte_duplicates":byte_duplicates,"pixel_duplicates":pixel_duplicates,
              "identical_pixels_conflicting_labels":conflicting_labels,
              "limitations":"Decoding/label-range/duplicate consistency audited; semantic correctness of every disease annotation not established. Near duplicates/leaf identities not audited."}
    output.write_text(json.dumps(report,indent=2)+"\n")
    assert rows == info["splits"]["train"]["num_examples"]
    assert len(samples) == len(names) == 39 and not failures
    torch.save({"images":torch.stack([samples[i][0] for i in range(39)]),
                "labels":torch.arange(39),"records":[samples[i][1] for i in range(39)],
                "class_names":names,"dataset_revision":hub["sha"]},root / "class_samples.pt")
    print(json.dumps({"rows":rows,"classes":len(names),"background_count":counts[4],
                      "decode_failures":len(failures),"byte_duplicates":len(byte_duplicates),
                      "pixel_duplicates":len(pixel_duplicates),"label_conflicts":len(conflicting_labels)},indent=2),flush=True)


if __name__ == "__main__":
    main()
