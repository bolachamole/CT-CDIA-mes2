# 2º Trabalho Prático — Text-to-SQL via Fine-Tuning

## Estrutura do repositório

```
.
├── README.md                       # este arquivo (complete com instruções reais)
├── requirements.txt                # versões FIXADAS
├── .gitignore
├── CHECKLIST.md                    # aderência aos requisitos
├── scripts/
│   ├── preprocess_spider.py        # Spider (train) -> formato de chat
│   ├── build_mmlu_suite.py         # monta as 150 questões (50 STEM / 50 Hum / 50 CS)
│   ├── train.py                    # fine-tuning LoRA/QLoRA
│   ├── eval_spider.py              # baseline + fine-tuned no dev split (Execution Accuracy)
│   └── eval_mmlu.py                # MMLU 5-shot, base e fine-tuned
├── custom_metrics/
│   └── execution_accuracy.py       # métrica DeepEval (VOCÊ implementa)
├── tests/
│   └── test_execution_accuracy.py  # avaliação via pytest
├── configs/
│   ├── lora_config_a.yaml          # configuração 1 de hiperparâmetros
│   └── lora_config_b.yaml          # configuração 2 (mínimo 2)
├── data/                           # datasets baixados aqui (NÃO versionar)
└── results/
    ├── baseline/                   # saídas/numeros do modelo base
    ├── finetuned/                  # saídas/numeros dos modelos fine-tuned
    └── mmlu/                       # acurácias MMLU (agregada e por categoria)
```

## Configuração do ambiente

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Baixe os datasets para `data/` (eles não vão para o Git):

```bash
# Spider: site oficial -> data/spider/
# MMLU: Hugging Face Hub (cais/mmlu) -> baixado pelo build_mmlu_suite.py
python scripts/build_mmlu_suite.py
```

## Reprodução dos resultados

Para rodar os arquivos localmente, execute os seguintes comandos:
```bash
# 1. Pré-processar o Spider train para formato de chat
python scripts/preprocess_spider.py

# 2. Baseline (modelo base, sem treino) no Spider dev
python scripts/eval_spider.py --model <BASE_MODEL> --split dev --out results/baseline/

# 3. Fine-tuning (rode para CADA config de hiperparâmetros)
python scripts/train.py --config configs/lora_config_a.yaml
python scripts/train.py --config configs/lora_config_b.yaml

# 4. Avaliar fine-tuned no Spider dev (MESMO procedimento do baseline)
python scripts/eval_spider.py --model <FT_MODEL_A> --split dev --out results/finetuned/

# 5. Métrica oficial via pytest
pytest tests/

# 6. Regressão MMLU (base e fine-tuned), 5-shot
python scripts/eval_mmlu.py --model <BASE_MODEL>  --out results/mmlu/
python scripts/eval_mmlu.py --model <FT_MODEL_A>  --out results/mmlu/
```

## Reprodutibilidade (obrigatório)

- **Seeds fixadas** em toda operação estocástica (init de pesos, amostragem, splits).
- **Decodificação determinística** na avaliação: greedy, `temperature = 0`.
- Documente o **hardware** (GPU/VRAM) no relatório.
- Discuta a possibilidade de **contaminação de dados** (Spider/MMLU vistos no pré-treino).

## Modelo e hardware

- Base sugerido (Colab T4, tier gratuito): `Qwen/Qwen2.5-3B-Instruct`, `meta-llama/Llama-3.2-3B-Instruct` ou `microsoft/Phi-3.5-mini-instruct`.
- Documente o **checkpoint exato** usado.
