# Gestos feitos a partir de frases

36 gestos de fala e de balcão do jogo Parle. Vieram do `babylon-cinema` (`frontend/game/assets/animations/kimodo`) em 02/01/2027, sem mudar um byte. A casa deles agora é aqui.

- **Origem:** o modelo Kimodo-SOMA-RP-v1.1, da NVIDIA, desenhou cada um a partir de uma frase. Ninguém foi filmado. A licença do modelo (NVIDIA Open Model License) diz que a NVIDIA não reivindica o que ele gera.
- **Nome:** situação e jeito. `contido` é um senhor, `expansivo` é uma moça animada, `neutro` é qualquer pessoa.
- **Usar num corpo:** `python tools/toon_kimodo.py SAIDA.json CORPO.glb talk-neutro`
- **Fazer outro:** `python tools/toon_kimodo.py --jobs JOBS.json`, depois `tools/kimodo/gen.py`, `to_clip.py` e `ease.py`.

Só entram aqui gestos que podem ser públicos. Os clipes do Mixamo, do BEAT e de vídeos ficam no jogo.
