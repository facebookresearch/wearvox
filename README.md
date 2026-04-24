# WearVox: An Egocentric Multichannel Voice Assistant Benchmark for Wearables

WearVox is the first benchmark specifically designed to evaluate voice assistants in realistic wearable scenarios using devices like AI glasses.

- **3,842** multi-channel, egocentric audio recordings collected via AI glasses
- **5** diverse task types:
  - Search-Grounded QA (547)
  - Closed-Book QA (588)
  - Side-Talk Rejection (1,082 - 500 queries duplicated from tool-calling)
  - Tool Calling (1,125)
  - Speech Translation (1,000)

Each recording is accompanied by rich audio metadata, enabling nuanced analysis of model performance under real-world constraints. Benchmarking results show that leading real-time Speech LLMs achieve accuracies ranging from **29% to 59%**, with substantial performance degradation on noisy outdoor audio.

---


## Dataset Structure

Each example in the dataset contains:
- `audio_query`: The beanformed single-channel egocentric audio query
- `audio_query_mc`: The multi-channel egocentric audio query
- `gt_transcript`: The ground-truth query transcript
- `ground_truth`: The ground-truth answer
- `task`: The aforementioned 5 tasks
- `text_prompt`: The task instruction for LLM
- `audio_metadata`: audio metadata


## Integrating Search Results

The released dataset does not, by default, include the search results needed for search-grounded QA. These search results can be obtained by joining the dataset with the [CRAG dataset](https://github.com/facebookresearch/CRAG) using the `id` field.
Below is an example of code that generates search-augmented input (in `data_public_rag.json`) in a straightforward manner. This approach was used by the baseline models in the WearVox paper.

```
import json
rag = {}
ragmeta = {}
for i in range(10):
    with open("crag_task_3_dev_v4/crag_task_3_dev_v4_" + str(i) + ".jsonl", "r") as f:
        line = f.readline()
        while line:
            data = json.loads(line)
            result = data["search_results"]
            for j in range(len(result)):
                del result[j]["page_result"]
            rag[data["interaction_id"]] = result
            ragmeta[data["interaction_id"]] = {}
            ragmeta[data["interaction_id"]]["query_time"] = data["query_time"]
            line = f.readline()

with open("data_public.json", "r", encoding='utf8') as f:
    data = json.load(f)
    for i in range(len(data)-1, -1, -1):
        if data[i]["task"] == "grounding":
            iid = data[i]["id"]
            references = ["<DOC>\npage_name: " + rag[iid][j]["page_name"] + "\npage_last_modified: " + rag[iid][j]["page_last_modified"] + "\npage_snippet: " + rag[iid][j]["page_snippet"] + "\n</DOC>" for j in range(len(rag[iid])) if rag[iid][j]["page_name"] is not None and rag[iid][j]["page_last_modified"] is not None and rag[iid][j]["page_snippet"].strip() != ""]
            query_time = ragmeta[iid]["query_time"]
            data[i]["text_prompt"] = f"""You are given an audio question, which was asked at {query_time}. Your task is to answer the question in as few words as possible."""
            if len(references) != 0:
                references = "\n".join(references)
                data[i]["text_prompt"] += f""" You are also provided with the references below, which may or may not help answer the question.
### References
{references}"""
with open("data_public_rag.json", "w", encoding='utf8') as f:
    json.dump(data, f, indent=1, ensure_ascii=False)
```

## Evaluation

The evaluation script is available in `eval.py`. Please refer to the **User Configuration** section within the script for setup details.

## Citations

```
@inproceedings{lin2025wearvox,
      title={WearVox: An Egocentric Multichannel Voice Assistant Benchmark for Wearables},
      author={Zhaojiang Lin and Yong Xu and Kai Sun and Jing Zheng and Yin Huang and Surya Teja Appini and Krish Narang and Renjie Tao and Ishan Kapil Jain and Siddhant Arora and Ruizhi Li and Yiteng Huang and Kaushik Patnaik and Wenfang Xu and Suwon Shon and Yue Liu and Ahmed A Aly and Anuj Kumar and Florian Metze and Xin Luna Dong},
      booktitle={The Fourteenth International Conference on Learning Representations},
      year={2026},
      url={https://arxiv.org/abs/2601.02391}
}
```

## License

The dataset is released [Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)](LICENSE) and is intended for benchmarking purposes only.
