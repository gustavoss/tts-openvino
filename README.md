# tts-openvino (v2 — Piper)

Servidor de Text-to-Speech com API compatível com a OpenAI
(`/v1/audio/speech`), rodando sobre **OpenVINO** (imagem oficial da Intel)
pra usar a GPU integrada (Iris Xe / Tiger Lake). **Esta versão substitui a
anterior baseada em SpeechT5** — aquela só falava inglês de forma decente;
essa usa **Piper**, que tem vozes de verdade em português do Brasil.

## Por que trocar de arquitetura

O `openvino_genai.Text2SpeechPipeline` (usado na v1) só sabe rodar a
família SpeechT5, e o `microsoft/speecht5_tts` foi treinado só em inglês.
Não existe fine-tune sério de SpeechT5 pra português publicado — então pt-BR
com aquela arquitetura não era viável.

O Piper resolve isso: tem vozes oficiais em pt_BR, é leve, e os modelos já
vêm prontos em **ONNX** — o que significa que dá pra importar o grafo
**direto no OpenVINO** (`Core().read_model()`), sem passar por
optimum-intel/torch. Resultado: container mais simples e mais leve que a
v1 (sem torch, sem transformers, sem datasets).

## Como funciona

1. O campo `model` da requisição é o **voice_id do Piper**
   (ex: `pt_BR-faber-medium`), não um model_id genérico do Hugging Face.
2. Na primeira vez que um voice_id é pedido, baixa o `.onnx` +
   `.onnx.json` do repositório oficial **rhasspy/piper-voices** no
   Hugging Face Hub (isso já é o "baixar sob demanda" que você pediu —
   `huggingface_hub` cuida do cache sozinho, não baixa de novo depois).
3. O grafo ONNX é importado direto no OpenVINO e compilado pro device
   configurado (GPU por padrão, cai pra CPU se falhar).
4. O texto é fonemizado com `espeak-ng` (mesma ferramenta que o Piper
   original usa) e convertido pros IDs de fonema que o modelo espera.
5. A inferência roda via `openvino.Core`, sem onnxruntime.

## Vozes pt_BR conhecidas

Segundo o `VOICES.md` oficial do projeto Piper (pode ter mudado — confira
[a lista de amostras](https://rhasspy.github.io/piper-samples/) ou o
[repositório de vozes](https://huggingface.co/rhasspy/piper-voices/tree/main/pt/pt_BR)
antes de escolher):

| voice_id                | Qualidade | Observação        |
|--------------------------|-----------|--------------------|
| `pt_BR-edresson-low`     | low       | mais rápida/leve   |
| `pt_BR-faber-medium`     | medium    | padrão deste projeto |
| `pt_BR-jeff-medium`      | medium    | -                  |

Qualquer outro idioma/voz do catálogo Piper também funciona — é só usar o
voice_id certinho (`<lang>_<PAIS>-<locutor>-<qualidade>`).

## Passo a passo

### 1. GID do grupo `render` no host

```bash
getent group render
```

Ajuste em `docker-compose.yml` (`group_add`).

### 2. Pasta de dados

```bash
mkdir -p /mnt/docker/tts-openvino
```

### 3. Build e subida

```bash
docker compose up -d --build
```

### 4. Testar

```bash
curl http://localhost:4051/health
```

```bash
curl http://localhost:4051/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
        "model": "pt_BR-faber-medium",
        "input": "Olá Gustavo, isso é um teste de voz em português rodando na GPU.",
        "response_format": "mp3"
      }' \
  -o teste.mp3
```

Com o SDK da OpenAI (Python):

```python
from openai import OpenAI

client = OpenAI(base_url="http://<ip-do-servidor>:4051/v1", api_key="não-usado")

with client.audio.speech.with_streaming_response.create(
    model="pt_BR-faber-medium",
    voice="",  # não usado nas vozes pt_BR (são single-speaker)
    input="Olá, isso é um teste.",
) as resp:
    resp.stream_to_file("teste.mp3")
```

## Campos da requisição

| Campo             | Uso                                                                 |
|--------------------|----------------------------------------------------------------------|
| `model`            | voice_id do Piper (ex: `pt_BR-faber-medium`), ou `tts-1`/`tts-1-hd` → cai no `DEFAULT_VOICE` |
| `voice`            | só importa em vozes **multi-speaker**: índice numérico do locutor. Vozes pt_BR listadas acima são single-speaker, então ignora. |
| `speed`            | 0.25–4.0. Controla a velocidade nativamente via `length_scale` do Piper (não é pós-processamento — é o próprio modelo gerando mais rápido/devagar) |
| `response_format`  | `mp3`, `opus`, `aac`, `flac`, `wav`, `pcm`                            |

## Variáveis de ambiente

| Variável                  | Padrão                  | Descrição                                                   |
|---------------------------|--------------------------|--------------------------------------------------------------|
| `OPENVINO_DEVICE`          | `GPU`                    | `GPU` ou `CPU`. Cai pra CPU sozinho se GPU falhar.           |
| `DEFAULT_VOICE`            | `pt_BR-faber-medium`     | Voz usada quando `model=tts-1` ou `tts-1-hd`.                |
| `MODEL_IDLE_TTL_SECONDS`   | `600`                    | Tempo de ociosidade até descarregar uma voz. `0` desativa.   |
| `HF_HOME`                  | `/data/hf-cache`         | Cache de download do Hugging Face (onde os `.onnx` ficam).   |
| `VOICES_REPO`              | `rhasspy/piper-voices`   | Repositório de onde as vozes são baixadas.                   |

## Limitações conhecidas

- **Ruído/variação estocástica**: o Piper usa parâmetros de ruído
  (`noise_scale`, `noise_w`) internamente pra dar naturalidade à fala. O
  frontend ONNX do OpenVINO pode tratar essas operações de forma
  ligeiramente diferente do onnxruntime original (em alguns casos,
  constant-folding reduz a variação entre gerações). A fala sai
  inteligível e natural, mas duas chamadas idênticas podem soar mais
  parecidas entre si do que soariam no Piper "original".
- **Fonemização depende do espeak-ng** instalado no container — qualidade
  de pronúncia de nomes próprios, siglas e números incomuns tende a
  refletir as limitações conhecidas do espeak-ng, não um problema do Piper
  em si.
- **Frases muito longas**: o texto é dividido em sentenças pelo próprio
  espeak-ng e concatenado sem pausa extra entre elas — pode soar um pouco
  corrido em textos com várias frases. Dá pra melhorar isso depois
  inserindo um pequeno silêncio entre os pedaços, se incomodar.
- **Licenças**: o binário `espeak-ng` é GPL (chamado aqui como processo
  externo via linha de comando, não linkado ao código Python). Os arquivos
  de voz do Piper têm licenças por voz — confira o `MODEL_CARD` de cada
  uma no repositório `rhasspy/piper-voices` antes de qualquer uso comercial.
- **Voice_id mal formatado**: o parser espera exatamente 3 partes
  separadas por hífen (`lang_PAIS-locutor-qualidade`). Se o Piper mudar a
  convenção de nomes no futuro, o parsing em `voice_repository.py` precisa
  ser ajustado.
