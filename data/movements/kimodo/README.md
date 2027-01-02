# Gestos feitos a partir de frases

36 gestos de fala e de balcão do jogo Parle. Vieram do `babylon-cinema` (`frontend/game/assets/animations/kimodo`) em 02/01/2027, sem mudar um byte. A casa deles agora é aqui.

- **Origem:** o modelo Kimodo-SOMA-RP-v1.1, da NVIDIA, desenhou cada um a partir de uma frase. Ninguém foi filmado. A licença do modelo (NVIDIA Open Model License) diz que a NVIDIA não reivindica o que ele gera: [texto da licença](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/), seção 2.4, e [página do modelo](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.1).
- **Nome:** situação e jeito. `contido` é um senhor, `expansivo` é uma moça animada, `neutro` é qualquer pessoa.
- **Usar num corpo:** `python tools/toon_kimodo.py SAIDA.json CORPO.glb talk-neutro`
- **Fazer outro:** `python tools/toon_kimodo.py --jobs JOBS.json`, depois `tools/kimodo/gen.py`, `to_clip.py` e `ease.py`.

Só entram aqui gestos que podem ser públicos. Os clipes do Mixamo, do BEAT e de vídeos ficam no jogo.

## A frase de cada um

| Gesto | Semente | Frase |
|---|---|---|
| `arrange-contido` | 42 | An elderly man standing behind a shop counter arranges small bread rolls on the counter in front with both hands, then rests both hands on the counter, slowly and calmly, with small restrained movements. |
| `bag-neutro` | 44 | A person standing behind a shop counter holds a small paper bag in the right hand and offers it forward at chest height, then brings the arm back, keeping the hands close to the body and below the chin, without stepping or turning the torso. |
| `beat-one-contido` | 66 | An elderly man standing on the sidewalk speaks with short downward beats of the right hand in front of the chest to emphasize words, keeping the hands close to the body and below the chin, without stepping or turning the torso, slowly and calmly, with small restrained movements. |
| `beat-one-expansivo` | 66 | A lively young woman standing on the sidewalk speaks with short downward beats of the right hand in front of the chest to emphasize words, keeping the hands close to the body and below the chin, without stepping or turning the torso, quickly, with energetic expressive movements. |
| `beat-one-neutro` | 66 | A person standing on the sidewalk speaks with short downward beats of the right hand in front of the chest to emphasize words, keeping the hands close to the body and below the chin, without stepping or turning the torso. |
| `beat-two-contido` | 67 | An elderly man standing on the sidewalk emphasizes the words with two small downward beats of both hands in front of the waist, then rests the hands, keeping the hands close to the body and below the chin, without stepping or turning the torso, slowly and calmly, with small restrained movements. |
| `beat-two-expansivo` | 67 | A lively young woman standing on the sidewalk emphasizes the words with two small downward beats of both hands in front of the waist, then rests the hands, keeping the hands close to the body and below the chin, without stepping or turning the torso, quickly, with energetic expressive movements. |
| `change-contido` | 45 | An elderly man standing behind a shop counter holds a few coins in the open right palm and offers them forward at chest height, then brings the arm back, slowly and calmly, with small restrained movements. |
| `deny-contido` | 19 | An elderly man standing on the sidewalk shakes the head and waves the open right hand side to side in front of the chest to say no, then lowers the arm, keeping the hands close to the body and below the chin, without stepping or turning the torso, slowly and calmly, with small restrained movements. |
| `deny-expansivo` | 19 | A lively young woman standing on the sidewalk shakes the head and waves the open right hand side to side in front of the chest to say no, then lowers the arm, quickly, with energetic expressive movements. |
| `deny-neutro` | 19 | A person standing on the sidewalk shakes the head and waves the open right hand side to side in front of the chest to say no, then lowers the arm. |
| `greet-neutro` | 11 | A person standing in place raises the right hand to chest height and gives a small friendly wave, then lowers the arm. |
| `listen-neutro` | 35 | A person standing in place nods the head twice while listening, with the arms relaxed at the sides. |
| `serve-neutro` | 46 | A person standing behind a shop counter places a small object on the counter in front with both hands, then brings the hands back. |
| `talk-contido` | 37 | An elderly man standing in place talks slowly with small hand gestures in front of the chest. |
| `talk-contido-b` | 136 | An elderly man standing in place talks slowly with small hand gestures in front of the chest. |
| `talk-contido-c` | 60 | An elderly man standing on the sidewalk talks with small hand gestures in front of the chest, keeping the hands close to the body and below the chin, without stepping or turning the torso, slowly and calmly, with small restrained movements. |
| `talk-expansivo` | 38 | A lively young woman standing in place talks quickly with energetic hand gestures in front of the chest. |
| `talk-left-neutro` | 65 | A person standing on the sidewalk talks with small gestures of the left hand in front of the chest while the right arm stays relaxed, keeping the hands close to the body and below the chin, without stepping or turning the torso. |
| `talk-neutro` | 36 | A person standing in place talks with small hand gestures in front of the chest. |
| `talk-neutro-b` | 60 | A person standing on the sidewalk talks with small hand gestures in front of the chest, keeping the hands close to the body and below the chin, without stepping or turning the torso. |
| `talk-open-contido` | 64 | An elderly man standing on the sidewalk talks and briefly opens both palms outward at waist height, then lets the hands rest, keeping the hands close to the body and below the chin, without stepping or turning the torso, slowly and calmly, with small restrained movements. |
| `talk-open-expansivo` | 64 | A lively young woman standing on the sidewalk talks and briefly opens both palms outward at waist height, then lets the hands rest, keeping the hands close to the body and below the chin, without stepping or turning the torso, quickly, with energetic expressive movements. |
| `talk-open-neutro` | 64 | A person standing on the sidewalk talks and briefly opens both palms outward at waist height, then lets the hands rest, keeping the hands close to the body and below the chin, without stepping or turning the torso. |
| `talk-palm-contido` | 61 | An elderly man standing on the sidewalk talks and turns the right palm up in front of the waist, moving it gently with the words, then lowers it, keeping the hands close to the body and below the chin, without stepping or turning the torso, slowly and calmly, with small restrained movements. |
| `talk-palm-neutro` | 61 | A person standing on the sidewalk talks and turns the right palm up in front of the waist, moving it gently with the words, then lowers it, keeping the hands close to the body and below the chin, without stepping or turning the torso. |
| `talk-roll-contido` | 63 | An elderly man standing on the sidewalk talks while rolling the right hand in small circles in front of the stomach, then lowers it, keeping the hands close to the body and below the chin, without stepping or turning the torso, slowly and calmly, with small restrained movements. |
| `talk-roll-expansivo` | 63 | A lively young woman standing on the sidewalk talks while rolling the right hand in small circles in front of the stomach, then lowers it, keeping the hands close to the body and below the chin, without stepping or turning the torso, quickly, with energetic expressive movements. |
| `talk-roll-neutro` | 63 | A person standing on the sidewalk talks while rolling the right hand in small circles in front of the stomach, then lowers it, keeping the hands close to the body and below the chin, without stepping or turning the torso. |
| `think-contido` | 16 | An elderly man standing on the sidewalk brings the right fist under the chin and tilts the head slightly, thinking, then lowers the hand, slowly and calmly, with small restrained movements. |
| `think-expansivo` | 16 | A lively young woman standing on the sidewalk brings the right fist under the chin and tilts the head slightly, thinking, then lowers the hand, keeping the hands close to the body and below the chin, without stepping or turning the torso, quickly, with energetic expressive movements. |
| `think-neutro` | 16 | A person standing in place brings the right hand to the chin and tilts the head, thinking, then lowers the hand. |
| `tongs-neutro` | 43 | A person standing behind a shop counter picks up a bread roll from the counter with the right hand and puts it into a small paper bag held in the left hand, keeping the hands close to the body and below the chin, without stepping or turning the torso. |
| `wipe-expansivo` | 141 | A lively young woman standing behind a shop counter wipes the counter in front with the right hand in slow small circles, then rests both hands on the counter, keeping the hands close to the body and below the chin, without stepping or turning the torso, quickly, with energetic expressive movements. |
| `wipe-neutro` | 41 | A person standing behind a shop counter wipes the counter in front with the right hand in slow small circles, then rests both hands on the counter. |
| `wipe-neutro-b` | 141 | A person standing behind a shop counter wipes the counter in front with the right hand in slow small circles, then rests both hands on the counter. |
