import os
import random
import torch
import sys
import itertools
from datasets import load_dataset
from torch.utils.data.dataset import Dataset

current_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(current_path)

PPL_TASKS = ["wikitext", "paloma_ptb", "c4"]
ACCURACY_TASKS = [
    "openbookqa",
    "arc_easy",
    "arc_challenge",
    "winogrande",
    "hellaswag",
    "piqa",
    "mathqa",
]
CALIBRATION_DATASETS = [
    "wikitext2",
    "ptb",
    "c4",
    "openbookqa",
    "arc_easy",
    "arc_challenge",
    "winogrande",
    "hellaswag",
    "piqa",
    "mathqa",
]

DATASET_ALIASES = {
    "wiki": "wikitext2",
    "wikitext": "wikitext2",
    "wikitext2": "wikitext2",
    "ptb": "ptb",
    "paloma_ptb": "ptb",
    "c4": "c4",
    "openb": "openbookqa",
    "openbook": "openbookqa",
    "openbookqa": "openbookqa",
    "arc_e": "arc_easy",
    "arc_easy": "arc_easy",
    "arc-c": "arc_challenge",
    "arc_c": "arc_challenge",
    "arc_challenge": "arc_challenge",
    "winog": "winogrande",
    "winogrande": "winogrande",
    "hellas": "hellaswag",
    "hellaswag": "hellaswag",
    "piqa": "piqa",
    "mathqa": "mathqa",
    "math_qa": "mathqa",
}


def canonical_dataset_name(name):
    key = name.lower().replace("-", "_")
    if key not in DATASET_ALIASES:
        raise NotImplementedError(f"Unknown dataset: {name}")
    return DATASET_ALIASES[key]


def _choice_block(labels, texts):
    return "\n".join(f"{label}. {text}" for label, text in zip(labels, texts))


def _format_openbookqa(doc):
    labels = doc["choices"]["label"]
    texts = doc["choices"]["text"]
    return (
        f"Question: {doc['question_stem']}\n"
        f"Choices:\n{_choice_block(labels, texts)}\n"
        f"Answer: {doc['answerKey']}"
    )


def _format_arc(doc):
    labels = doc["choices"]["label"]
    texts = doc["choices"]["text"]
    return (
        f"Question: {doc['question']}\n"
        f"Choices:\n{_choice_block(labels, texts)}\n"
        f"Answer: {doc['answerKey']}"
    )


def _format_winogrande(doc):
    answer = doc["option1"] if str(doc["answer"]) == "1" else doc["option2"]
    return (
        f"Sentence: {doc['sentence']}\n"
        f"Choices:\n1. {doc['option1']}\n2. {doc['option2']}\n"
        f"Answer: {answer}"
    )


def _format_hellaswag(doc):
    endings = doc["endings"]
    label = int(doc["label"])
    labels = ["A", "B", "C", "D"]
    return (
        f"Context: {doc['ctx']}\n"
        f"Choices:\n{_choice_block(labels, endings)}\n"
        f"Answer: {labels[label]}"
    )


def _format_piqa(doc):
    label = int(doc["label"])
    choices = [doc["sol1"], doc["sol2"]]
    return (
        f"Question: {doc['goal']}\n"
        f"Choices:\n1. {choices[0]}\n2. {choices[1]}\n"
        f"Answer: {choices[label]}"
    )


def _format_mathqa(doc):
    return (
        f"Question: {doc['Problem']}\n"
        f"Choices: {doc['options']}\n"
        f"Answer: {doc['correct']}"
    )


def _load_c4_train_texts(dataset_cache_dir=None, max_streamed_docs=4096):
    local_path = os.path.join(parent_path, "utils", "c4-train.json")
    if os.path.exists(local_path):
        traindata = load_dataset("json", data_files=local_path)["train"]
        return traindata["text"]

    traindata = load_dataset(
        "allenai/c4",
        "en",
        split="train",
        data_files={"train": "en/c4-train.00000-of-01024.json.gz"},
        streaming=True,
        cache_dir=dataset_cache_dir,
        verification_mode="no_checks",
    )
    return [doc["text"] for doc in itertools.islice(traindata, max_streamed_docs)]


def _load_c4_validation_texts(dataset_cache_dir=None, max_streamed_docs=2000):
    local_path = os.path.join(parent_path, "utils", "c4-validation.json")
    if os.path.exists(local_path):
        valdata = load_dataset("json", data_files=local_path)["train"]
        return valdata["text"]

    valdata = load_dataset(
        "allenai/c4",
        "en",
        split="validation",
        data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"},
        streaming=True,
        cache_dir=dataset_cache_dir,
        verification_mode="no_checks",
    )
    return [doc["text"] for doc in itertools.islice(valdata, max_streamed_docs)]


def _load_calibration_texts(name, dataset_cache_dir=None):
    name = canonical_dataset_name(name)
    if name == "c4":
        return _load_c4_train_texts(dataset_cache_dir=dataset_cache_dir)
    if name == "ptb":
        traindata = load_dataset(
            "parquet",
            data_files={
                "train": "hf://datasets/FALcon6/ptb_text_only/penn_treebank/train/0000.parquet"
            },
            split="train",
            cache_dir=dataset_cache_dir,
        )
        return traindata["sentence"]
    if name == "wikitext2":
        traindata = load_dataset(
            "wikitext",
            "wikitext-2-raw-v1",
            split="train",
            cache_dir=dataset_cache_dir,
        )
        return traindata["text"]
    if name == "openbookqa":
        traindata = load_dataset(
            "allenai/openbookqa",
            "main",
            split="train",
            cache_dir=dataset_cache_dir,
        )
        return [_format_openbookqa(doc) for doc in traindata]
    if name == "arc_easy":
        traindata = load_dataset(
            "allenai/ai2_arc",
            "ARC-Easy",
            split="train",
            cache_dir=dataset_cache_dir,
        )
        return [_format_arc(doc) for doc in traindata]
    if name == "arc_challenge":
        traindata = load_dataset(
            "allenai/ai2_arc",
            "ARC-Challenge",
            split="train",
            cache_dir=dataset_cache_dir,
        )
        return [_format_arc(doc) for doc in traindata]
    if name == "winogrande":
        traindata = load_dataset(
            "allenai/winogrande",
            "winogrande_xl",
            split="train",
            cache_dir=dataset_cache_dir,
        )
        return [_format_winogrande(doc) for doc in traindata]
    if name == "hellaswag":
        traindata = load_dataset(
            "Rowan/hellaswag",
            split="train",
            cache_dir=dataset_cache_dir,
        )
        return [_format_hellaswag(doc) for doc in traindata]
    if name == "piqa":
        traindata = load_dataset(
            "baber/piqa",
            split="train",
            cache_dir=dataset_cache_dir,
        )
        return [_format_piqa(doc) for doc in traindata]
    if name == "mathqa":
        traindata = load_dataset(
            "swiss-ai/math_qa",
            split="train",
            cache_dir=dataset_cache_dir,
        )
        return [_format_mathqa(doc) for doc in traindata]
    raise NotImplementedError(f"Unknown dataset: {name}")


def get_calib_train_data(name, tokenizer, nsamples, seqlen=2048, seed=3, batch_size=1, dataset_cache_dir=None):
    name = canonical_dataset_name(name)
    rng = random.Random(seed)
    cache_file = f"cache/{name}_{nsamples}_{seqlen}_{seed}_{batch_size}.pt"
    if not os.path.exists("cache"):
        os.makedirs("cache")
    if os.path.exists(cache_file):
        traindataset = torch.load(cache_file, map_location="cpu")
        return traindataset

    texts = [text for text in _load_calibration_texts(name, dataset_cache_dir) if text]
    tot_text = "\n\n".join(texts)
    if not tot_text:
        raise ValueError(f"No calibration text was loaded for {name}.")

    traindataset = []
    current_batch = []
    max_tries = max(nsamples * batch_size * 50, 1000)
    tries = 0
    while len(traindataset) < nsamples and tries < max_tries:
        tries += 1
        i = rng.randint(0, max(0, len(tot_text) - seqlen - 1))
        j = i + seqlen * 10
        trainenc = tokenizer(tot_text[i:j], return_tensors="pt")
        if trainenc.input_ids.shape[1] < seqlen:
            continue
        current_batch.append(trainenc.input_ids[:, :seqlen])
        if len(current_batch) == batch_size:
            inp = torch.cat(current_batch, dim=0)
            attention_mask = torch.ones_like(inp)
            traindataset.append({"input_ids": inp, "attention_mask": attention_mask})
            current_batch = []
    if len(traindataset) < nsamples:
        raise RuntimeError(
            f"Only built {len(traindataset)} calibration batches for {name}; "
            f"requested {nsamples}. Try a smaller seqlen or check dataset availability."
        )
    torch.save(traindataset, cache_file)
    return traindataset



def get_wikitext2(nsamples, seed, seqlen, tokenizer, dataset_cache_dir=None):
    traindata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='train', cache_dir=dataset_cache_dir)
    testdata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test', cache_dir=dataset_cache_dir)

    trainenc = tokenizer("\n\n".join(traindata['text']), return_tensors='pt')
    testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')

    import random
    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, testenc

def get_ptb(nsamples, seed, seqlen, tokenizer, dataset_cache_dir=None):
    traindata = load_dataset(
        "parquet",
        data_files={"train": "hf://datasets/FALcon6/ptb_text_only/penn_treebank/train/0000.parquet"},
        split="train",
        cache_dir=dataset_cache_dir,
    )
    valdata = load_dataset(
        "parquet",
        data_files={"validation": "hf://datasets/FALcon6/ptb_text_only/penn_treebank/validation/0000.parquet"},
        split="validation",
        cache_dir=dataset_cache_dir,
    )

    trainenc = tokenizer("\n\n".join(traindata['sentence']), return_tensors='pt')
    testenc = tokenizer("\n\n".join(valdata['sentence']), return_tensors='pt')

    import random
    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, testenc

def get_c4(nsamples, seed, seqlen, tokenizer):
    traindata = load_dataset("json", data_files="utils/c4-train.json")['train']
    valdata = load_dataset("json", data_files="utils/c4-validation.json")['train']

    import random
    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        while True:
            i = random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
            if trainenc.input_ids.shape[1] >= seqlen:
                break
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))

    import random
    random.seed(0)
    valenc = []
    for _ in range(256):
        while True:
            i = random.randint(0, len(valdata) - 1)
            tmp = tokenizer(valdata[i]['text'], return_tensors='pt')
            if tmp.input_ids.shape[1] >= seqlen:
                break
        i = random.randint(0, tmp.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        valenc.append(tmp.input_ids[:, i:j])
    valenc = torch.hstack(valenc)
    class TokenizerWrapper:
        def __init__(self, input_ids):
            self.input_ids = input_ids
    valenc = TokenizerWrapper(valenc)

    return trainloader, valenc 



def get_ptb_new(nsamples, seed, seqlen, tokenizer, dataset_cache_dir=None):
    from datasets import load_dataset
    traindata = load_dataset('ptb_text_only', 'penn_treebank', split='train', cache_dir=dataset_cache_dir)
    testdata = load_dataset('ptb_text_only', 'penn_treebank', split='test', cache_dir=dataset_cache_dir)

    trainenc = tokenizer(" ".join(traindata['sentence']), return_tensors='pt')
    testenc = tokenizer(" ".join(testdata['sentence']), return_tensors='pt')

    import random
    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, testenc

def get_c4_new(nsamples, seed, seqlen, tokenizer):
    traindata = load_dataset("json", data_files="utils/c4-train.json")['train']
    valdata = load_dataset("json", data_files="utils/c4-validation.json")['train']

    import random
    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        while True:
            i = random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
            if trainenc.input_ids.shape[1] >= seqlen:
                break
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))

    valenc = tokenizer(' '.join(valdata[:1100]['text']), return_tensors='pt')
    valenc = valenc.input_ids[:, :(256 * seqlen)]

    class TokenizerWrapper:
        def __init__(self, input_ids):
            self.input_ids = input_ids
    valenc = TokenizerWrapper(valenc)

    return trainloader, valenc
def get_loaders(name, nsamples=128, seed=0, seqlen=2048, tokenizer=None):
    if 'wikitext2' in name:
        return get_wikitext2(nsamples, seed, seqlen, tokenizer)
    if 'ptb' in name:
        if 'new' in name:
            return get_ptb_new(nsamples, seed, seqlen, tokenizer)
        return get_ptb(nsamples, seed, seqlen, tokenizer)
    if 'c4' in name:
        if 'new' in name:
            return get_c4_new(nsamples, seed, seqlen, tokenizer)
        return get_c4(nsamples, seed, seqlen, tokenizer)
    
    
    
def get_test_data(name, tokenizer, seq_len=2048, batch_size = 4):
    class IndexDataset(Dataset):
        def __init__(self, tensors):
            self.tensors = tensors

        def __getitem__(self, index):
            return self.tensors[index]

        def __len__(self):
            return len(self.tensors)
    ####
    def process_data(samples, tokenizer, seq_len, field_name):
        test_ids = tokenizer("\n\n".join(samples[field_name]), return_tensors='pt').input_ids[0]
        test_ids_batch = []
        nsamples = test_ids.numel() // seq_len

        for i in range(nsamples):
            batch = test_ids[(i * seq_len):((i + 1) * seq_len)]
            test_ids_batch.append(batch)
        test_ids_batch = torch.stack(test_ids_batch)
        return IndexDataset(tensors=test_ids_batch)
    ####
    if 'wikitext2' in name:
        test_data = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
        test_dataset = process_data(test_data, tokenizer, seq_len, 'text')
    if 'ptb' in name:
        test_data = load_dataset(
            "parquet",
            data_files={
                "test": "hf://datasets/FALcon6/ptb_text_only/penn_treebank/test/0000.parquet"
            },
            split="test",
        )
        test_dataset = process_data(test_data, tokenizer, seq_len, 'sentence')
    elif 'c4' in name:
        test_texts = _load_c4_validation_texts(max_streamed_docs=2000)
        test_dataset = process_data({"text": test_texts[:2000]}, tokenizer, seq_len, 'text')
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return test_loader
