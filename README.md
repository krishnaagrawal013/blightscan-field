# BlightScan-Field

A potato farmer photographs a leaf and picks their village or town. BlightScan-Field says whether it looks like early blight, late blight or a healthy leaf, combines that with the next 3 days of weather, and gives a spray decision (spray now, spray soon, monitor or no action) with a suggested spraying window. Built for AWS Winter Hacks 2026.

## How it works

```mermaid
flowchart LR
    P[Leaf photo] --> M[ResNet-18]
    M --> G["Grad-CAM heatmap<br/>(sure results only)"]
    L[Village or town] --> W[Open-Meteo 3-day forecast]
    W --> R[Blight weather rule]
    M --> A[Advice and spray window]
    R --> A
```

The model has four classes: early blight, healthy, late blight and "Other" (not a potato leaf). A photo whose top class is Other is rejected and gets no advice. The photo is processed in memory and is not saved.

**"Not sure" rule.** The app says it is not sure if the top probability is below 0.70, or (unless the top class is Other) if it is less than 0.50 ahead of the second. It then asks for a closer photo and, if late blight is one of the top two, gives the late blight advice. On validation photos the rule answers 91.6% of them, with 97.1% accuracy on those answered (an optimistic figure, as validation was also used to pick the model).

**Weather rule.** The next 72 hours are read as three 24-hour blocks.

- Late blight: a blight day has at least 6 hours at 7.2 to 26.6 °C with humidity of 90% or more. Two blight days in a row is High risk, any blight day is Medium, none is Low.
- Early blight: a wet day has at least 6 hours of 90% humidity or at least 1 mm of rain. Two or more wet days is Raised risk.
- Spray window (only when spraying is advised): within 24 hours, between 6 AM and 6 PM, wind no more than 15 km/h, and no rain for that hour and the next four.

The app never names a chemical. It tells the farmer to follow the product label and ask the local agriculture officer.

## Results

Test set: 2,718 photos (2,268 potato leaves and 450 "Other"), scored once per model. Details in [results/test_results.md](results/test_results.md).

| Test measure | CNN trained from scratch | Fine-tuned ResNet-18 (used in the app) |
|---|---|---|
| Macro-F1 (4 classes) | 0.892 | **0.957** |
| Accuracy | 0.881 | **0.952** |
| Disease-only F1 | 0.864 | **0.943** |
| Late blight recall | 0.898 | **0.932** |

The "Other" photos are easy for the fine-tuned model (all 450 correct). On potato leaves alone its accuracy is about 94% (2,137 of 2,268, from the confusion matrix).

## Limits

- **Early and late blight get mixed up.** This is the biggest error: on the test set, 36 early blight photos were called late blight and 47 the other way round.
- **Narrow data.** The leaf photos come from 3 places in Uttar Pradesh in one season. Leakage between photos of the same plant cannot be ruled out.
- **Not tested on real phone photos yet.** It works best with a single, clear leaf.
- **Other plants are not covered.** A mango or tomato leaf will probably be called one of the potato classes.
- **The weather rule is a rule of thumb.** It has not been validated by an agronomist or against observed outbreaks.
- **Decision support only**, not a replacement for an agronomist.

## AWS

- One Docker container on Amazon EC2 runs the Streamlit page and the FastAPI backend. Only the page is exposed.
- The model weights are in a private Amazon S3 bucket and are downloaded when the container starts.
- Access is through an IAM role limited to that bucket, so there are no keys in the code or the image.

The live demo ran on EC2 during the event and is stopped afterwards.

## Run it

The model weights are not in this repository. Both ways of running need `resnet18_ft_best.pt` and `classes.json`.

### Locally (Windows PowerShell, Python 3.14)

Put the two files in `models/resnet18_ft_layer4/`, then:

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Start the backend in one terminal:

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api:app --port 8000
```

Start the page in a second terminal, then open http://127.0.0.1:8501:

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

### With Docker

The container downloads the two files from `s3://MODEL_BUCKET/MODEL_PREFIX/`.

```powershell
docker build -t blightscan .
```

```powershell
docker run -d --name blightscan --restart unless-stopped -e MODEL_BUCKET=your-bucket -e MODEL_PREFIX=your/folder -e AWS_DEFAULT_REGION=your-region -p 80:8501 blightscan
```

`your-region` is the bucket's region, for example `ap-south-1`.

```powershell
docker logs -f blightscan
```

On EC2 the credentials come from the instance's IAM role: read access (`s3:GetObject`, `s3:ListBucket`) limited to the model folder of that bucket. If the log says "Unable to locate credentials", set the instance's metadata response hop limit to 2.

## Credits and licences

- Potato leaf photos: PLDD-UP, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), Mendeley Data, [DOI 10.17632/3j4nfkvp2n.1](https://doi.org/10.17632/3j4nfkvp2n.1). Black borders were trimmed and photos resized.
- "Other" photos: Open Images V7, listed as [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Per-photo credits are in [CREDITS.md](CREDITS.md).
- Starting weights: ImageNet-pretrained ResNet-18 from torchvision.
- Weather forecasts and place search: [Open-Meteo](https://open-meteo.com/).

## Built with

- AI coding tool: **Claude Code**
- Python, PyTorch, torchvision, FastAPI, Streamlit
- Kaggle (training), Docker, Amazon EC2, S3, IAM, boto3
