FROM python:3.12-slim

ENV PYTHONPATH=/workspace

WORKDIR /workspace

COPY src /workspace/src

RUN pip install --upgrade pip
RUN pip install numpy==2.3.5
RUN pip install pandas==2.3.3
RUN pip install scipy==1.16.2
RUN pip install matplotlib==3.10.6
RUN pip install seaborn==0.13.2

RUN apt-get update && apt-get install -y zsh

ENTRYPOINT ["/bin/zsh"]
