# Stochastic factors can matter: improving robust growth under ergodicity.

This repository contains the implementation of the research paper **Stochastic factors can matter: improving optimal growth under ergodicity**, by Balint Binkert, David Itkin, Paul Mangers Bastian and Josef Teichmann.

```
B.~Binkert, D.~Itkin, P.~M.~Bastian, and J.~Teichmann,
Stochastic factors can matter: Improving robust growth under ergodicity,
arXiv preprint arXiv:2512.24906 [q-fin.MF], 2025.
https://arxiv.org/abs/2512.24906
```

To run the code, start by building the Docker image:
```
sudo docker build -t stochastic-factors-can-matter:latest .
```
This builds all dependencies. You can then run the Docker image with an interactive `zsh` shell using the below command. Note that you need to mount a Docker Volume using the optional argument `-v $(pwd)/results:/workspace/results` so that you can access the generated plots outside of Docker, in the `$(pwd)/results` folder of your local machine.
```
sudo docker run -it -v $(pwd)/results:/workspace/results stochastic-factors-can-matter:latest
```
From inside the Docker image, you can launch the code for Section 7.3 of our paper by running
- Gaussian example of Section 7.3.1
    ```
    python3 src/examples/gaussian/main.py true
    ```
  If you only want to reproduce the plots from the paper, you can set the `debug_mode` flag above to `false`.
- Student-T example of Section 7.3.2
    ```
    python3 src/examples/stochastic_volatility/main.py
    ```
- Stochastic Volatility example of Section 7.3.3
    ```
    python3 src/examples/student_t/main.py
    ```

**Acknowledgment**: The authors thank OpenAI's ChatGPT for help with rewriting and improving the codebase, as well as for supporting with the derivation of some of the analytical formulas.
