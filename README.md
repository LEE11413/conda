# 오픈소스 프로젝트 실행 실습 보고서

## 1. 문제 분석
오픈소스 프로젝트는 내려받는 것만으로 실행되지 않는다. 프로젝트마다 요구하는 Python 버전과 패키지가 다르고 다른 프로젝트의 환경과 충돌할 수 있으므로, Conda를 활용하여 프로젝트별 독립된 가상환경을 구성해야 한다. 또한 `requirements.txt`에는 실행에 필요한 모든 패키지가 기록되어 있다고 보장할 수 없어, 오류가 발생하면 원인을 파악하고 필요한 패키지를 추가로 설치해야 한다.

본 실습에서 다루는 문제는 GitHub에 공개된 오픈소스 프로젝트 `pytorch-image-models(timm)`를 활용하여 이미지 분류를 수행하는 것이다. timm은 다양한 이미지 분류 모델과 사전 학습 가중치를 제공하는 라이브러리이며, 본 실습에서 사용하는 `mobilenetv3_large_100` 모델은 ImageNet 데이터셋의 1,000개 클래스를 대상으로 학습되어 입력 이미지의 객체를 분류하고 클래스별 예측 확률을 출력한다. 따라서 본 실습에서는 해당 모델을 이용하여 ImageNet의 1,000개 클래스 목록에 포함된 객체를 대상으로 새롭게 수집한 이미지 5장을 분류하고, 각 이미지에 대한 예측 확률 상위 5개(Top-5)를 확인하는 것을 문제로 정의한다.

이 문제에는 다음과 같은 제약 조건이 있다. 첫째, 모델은 ImageNet의 1,000개 클래스를 대상으로 학습되었으므로 분류할 이미지는 해당 클래스 목록에 포함된 객체여야 한다. 목록에 없는 객체가 입력되더라도 모델은 별도의 새로운 클래스로 인식하지 못하고 기존 1,000개 클래스 중 하나로 예측할 수 있다. 둘째, 모델은 이미지의 특징을 바탕으로 확률을 계산하므로 예측 결과가 실제 객체와 항상 일치하지는 않는다. 따라서 예측된 상위 라벨과 확률을 실제 이미지의 내용과 비교하여 분석할 필요가 있다.

## 2. 실습 목표
본 실습에서는 Conda를 활용하여 오픈소스 프로젝트에 적합한 독립적인 Python 실행 환경을 구성하고, GitHub에 공개된 timm 프로젝트를 로컬 환경에서 실행하는 것을 목표로 하였다. 또한 프로젝트 실행에 필요한 패키지를 설치하고, 실행 중 오류가 발생하면 오류 메시지를 확인하여 원인을 파악하고 해결하는 과정에 중점을 두었다.

아울러 MobileNetV3 Large 100 모델을 활용하여 ImageNet의 1,000개 클래스 목록에 포함된 객체를 대상으로 Google 이미지 검색을 통해 새로운 이미지 5장을 수집하고 분류하고자 하였다. 또한 각 이미지에 대한 상위 5개 예측 라벨과 확률을 확인하고자 하였다. 이를 통해 사전 학습된 이미지 분류 모델을 이용하여 새로운 이미지를 분류하고, 실제 이미지의 객체와 모델의 예측 결과를 비교하는 것을 목표로 하였다.

마지막으로 실습 과정과 결과를 Markdown 문법을 활용하여 GitHub의 README.md 파일로 작성하고, 이를 PDF로 출력하여 보고서로 정리하고자 하였다.

## 3. 실습 내용
### 3.1 새로운 가상환경 생성 및 활성화
![가상환경 생성 화면](images/01_conda_create.png)

강의에서 사용한 환경과 구분하기 위해 `timm4`라는 새로운 이름의 Conda 가상환경을 Python 3.12 버전으로 생성하였다. `-n` 옵션은 가상환경의 이름을 지정하고, `python=3.12`는 해당 환경에 설치할 Python 버전을 지정한다. 화면에는 환경이 생성될 경로와 이 환경에 설치될 사양(`python=3.12`)이 출력되었다.

![가상환경 활성화 화면](images/02_conda_activate.png)

환경 생성이 완료된 뒤 `conda activate timm4` 명령어로 가상환경을 활성화하였다. 프롬프트 앞부분이 `(base)`에서 `(timm4)`로 바뀐 것을 통해 새로운 환경이 활성화되었음을 확인할 수 있다.

### 3.2 작업 폴더 생성 및 오픈소스 프로젝트 복제
![git clone 실행 화면](images/03_git_clone.png)

실습을 위한 작업 폴더 `anacondaproject`를 `mkdir`로 생성하고 `cd`로 이동한 뒤, `git clone` 명령어로 Hugging Face의 pytorch-image-models(timm) 저장소를 처음부터 다시 복제하였다. 화면에서 보듯이 복제가 오류 없이 완료되었고, 이를 통해 프로젝트의 소스 코드를 로컬 환경에 확보하였다.

### 3.3 필요한 패키지 설치
![패키지 설치 시작 화면](images/04_pip_install.png)

복제한 `pytorch-image-models` 폴더로 이동한 뒤, `pip install -r requirements.txt` 명령어로 프로젝트가 요구하는 패키지를 한 번에 설치하였다. `-r` 옵션은 파일에 나열된 패키지를 모두 설치하도록 하는 옵션이다. 화면에는 requirements.txt의 각 줄에 해당하는 torch, torchvision, pyyaml, huggingface_hub, safetensors, numpy 등이 차례로 수집되는 과정이 출력되었다.

![패키지 설치 완료 화면](images/05_pip_done.png)

설치가 끝나자 `Successfully installed` 메시지와 함께 설치된 패키지 목록이 출력되었다. torch 2.15.0, torchvision 0.29.2 등이 정상적으로 설치되어 프로젝트를 실행할 준비가 완료되었다.

### 3.4 분류할 이미지 준비
![분류에 사용한 이미지 5장](images/06_images_folder.png)

분류에 사용할 이미지는 ImageNet 1,000개 클래스 목록에서 서로 다른 객체 5가지를 고른 뒤, 해당 단어로 Google 이미지 검색을 하여 내려받았다. 내려받은 이미지는 프로젝트 폴더 안의 `images` 폴더에 `img1.jpg`부터 `img5.jpg`로 저장하였다. 각 이미지의 검색어는 다음과 같다.

| 파일 | 검색어 (ImageNet 클래스) |
|---|---|
| img1.jpg | goldfish |
| img2.jpg | ostrich |
| img3.jpg | pelican |
| img4.jpg | sports car |
| img5.jpg | Egyptian cat |

### 3.5 이미지 분류 실행
![추론 실행 명령어와 img1 결과](images/07_result_img1.png)

이미지 분류를 수행하기 위해 `inference.py`를 다음 옵션으로 실행하였다.

```
python inference.py --data-dir ./images --model mobilenetv3_large_100 --pretrained --device cpu --topk 5
 --workers 0 --batch-size 1
```

각 옵션의 의미는 다음과 같다. `--data-dir ./images`는 분류할 이미지가 저장된 폴더를 지정하고, `--model mobilenetv3_large_100`은 사용할 이미지 분류 모델을 선택한다. `--pretrained`는 사전 학습된 가중치를 사용하도록 설정하며, `--device cpu`는 CPU를 이용하여 실행하도록 지정한다. `--topk 5`는 예측 확률이 높은 상위 5개의 결과를 출력하도록 설정한다. `--workers 0`은 데이터 로딩에 별도의 작업 프로세스를 사용하지 않도록 하고, `--batch-size 1`은 한 번에 이미지 한 장씩 처리하도록 설정한 것이다.

다만 `inference.py` 실행 과정에서 pandas를 사용하는 부분에 문제가 발생하였다. 이에 부득이하게 pandas를 사용하지 않도록 `inference.py`의 관련 코드를 수정한 후 다시 실행하였다.

실행이 완료되면 사전 학습된 가중치를 불러와 모델을 초기화하고, 입력된 이미지별 예측 라벨(label)과 확률(prob)을 출력한다. 실행 결과, img1은 goldfish로 예측되었으며, 해당 클래스의 예측 확률은 94.09%로 나타났다.

![img2, img3 분류 결과](images/08_result_img2_3.png)

img2는 ostrich가 90.23%, img3는 pelican이 90.77%의 확률로 가장 높게 예측되었다.

![img4, img5 분류 결과](images/09_result_img4_5.png)

img4는 sports car가 92.64%의 확률로 가장 높게 예측되었다. 반면 img5는 Mexican hairless가 28.21%로 1위였고, 검색어였던 Egyptian cat은 8.21%로 2위였다. 1위 확률이 앞의 네 장에 비해 크게 낮아, 모델이 이 이미지를 분명하게 판단하지 못했음을 알 수 있다.

### 3.6 분류 결과 정리
아래 표에서는 각 이미지의 Top-1 예측 결과와 확률을 요약하였으며, 전체 Top-5 예측 라벨과 확률은 앞선 이미지 분류 실행 결과 화면에 제시하였다.

| 이미지 | 검색어 | Top-1 예측 | 확률 | 일치 여부 |
|---|---|---|---|---|
| img1 | goldfish | goldfish, Carassius auratus | 94.09% | 일치 |
| img2 | ostrich | ostrich, Struthio camelus | 90.23% | 일치 |
| img3 | pelican | pelican | 90.77% | 일치 |
| img4 | sports car | sports car, sport car | 92.64% | 일치 |
| img5 | Egyptian cat | Mexican hairless | 28.21% | 불일치 |

새로 수집한 이미지 5장을 mobilenetv3_large_100 모델로 분류한 결과, img1부터 img4까지는 검색에 사용한 클래스가 Top-1로 예측되었고 확률도 90% 이상으로 높았다. 반면 img5는 검색어인 Egyptian cat이 Top-1이 아니라 2위(8.21%)로 나왔고, 1위는 개 품종인 Mexican hairless(28.21%)였다. Top-5에도 Boston bull, toy terrier, Italian greyhound 등 대부분 개 품종이 포함되어, 이 이미지에서는 모델이 고양이와 개 품종을 구분하지 못하고 혼동했음을 확인할 수 있다.

## 4. 결과 고찰
이번 실습에서는 `conda create`와 `conda activate`를 통해 독립적인 가상환경을 생성하고 활성화하였으며, `git clone`으로 오픈소스 프로젝트를 복제하고 `pip install -r requirements.txt`로 필요한 패키지를 설치하였다. 이를 통해 각 명령어의 기능과 오픈소스 프로젝트를 실행하기 위한 기본적인 작업 순서를 확인할 수 있었다.

실습 중 가장 어려웠던 점은 `inference.py` 실행 과정에서 pandas를 정상적으로 사용할 수 없었던 것이다. 패키지를 설치했음에도 문제가 해결되지 않아 부득이하게 pandas를 사용하지 않도록 코드를 수정한 뒤 실행하였다. 이를 통해 실행 오류가 발생했을 때 오류 메시지를 확인하고, 필요한 경우 코드 수정 등을 통해 문제를 해결하는 과정이 중요하다는 점을 알게 되었다. 또한 이미지 분류 결과를 실제 이미지와 비교하면서 모델의 예측이 항상 실제 객체와 일치하지는 않는다는 점도 확인할 수 있었다.
