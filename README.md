# Teste de Grama

Um campo aberto de 1 km por 1 km coberto de grama, feito só para **testar e medir técnicas de grama leve e bonita**
(para usar depois em outros projetos). Não tem objetivo nem pontuação: você anda pelo campo e liga e desliga as
técnicas para ver o que cada uma faz no fps.

Cada folha é geometria de verdade (curva, afina na ponta, balança no vento, se afasta de você quando você passa).
Perto tem 512 folhas por metro quadrado; no total aparecem uns 500 mil folhas na tela ao mesmo tempo, e no seu PC isso roda perto de 300 fps em 3440 x 1440.

## Como abrir

1. Uma vez só: dê dois cliques em `install.bat` (cria o ambiente Python e instala pyglet e numpy).
2. Sempre: `play.bat`. Se der erro, o motivo fica em `data\log.txt`.

## Controles

| Tecla | O que faz |
|---|---|
| mouse, W A S D | olhar e andar (o mouse fica preso na janela) |
| Shift | corre |
| C | agacha (no modo voo, desce) |
| F | liga e desliga o modo voo (Espaço sobe) |
| 1 | frustum culling: não desenha o que está fora da tela |
| 2 | LOD: menos folhas e folhas mais simples quanto mais longe |
| 3 | vento |
| 4 | pinta cada nível de LOD (vermelho perto, verde no meio, azul longe) |
| 5 | wireframe |
| 6 | vsync (começa desligado, pra o fps mostrar o que o PC aguenta de verdade) |
| `-` e `=` | menos e mais densidade de grama |
| `[` e `]` | distância máxima da grama (de 40 a 440 m) |
| `,` e `.` | baixa e sobe o sol |
| H | esconde o painel |
| Esc | menu (Q sai) |

Dica: aperte **F**, suba uns 8 m e aperte **4**. Dá pra ver os anéis de LOD em volta de você.

## O painel

- **fps e ms** do quadro inteiro.
- **GPU**: quanto cada parte custa na placa. *culling* é a decisão do que desenhar, *chão*, *grama* e *céu* são os desenhos.
- **Tiles na tela**: o campo é dividido em quadradinhos de 2 m; mostra quantos passaram do culling.
- **Lâminas** perto, meio e longe: quantas folhas foram desenhadas em cada nível de detalhe.
- **Triângulos de grama**: o total.

Se aparecer "CORTADO", você desligou o LOD ou o culling com densidade alta e a quantidade passou do que cabe no
buffer (3 milhões de folhas por nível). Isso é de propósito: mostra o quanto essas técnicas poupam.

## Medir sem abrir janela

Dentro da pasta, no PowerShell:

```powershell
.venv\Scripts\python.exe -m game.main --offscreen 3440x1440 --bench --measure 4
```

Compara tudo ligado contra cada técnica desligada e imprime a tabela. Para só uma foto:

```powershell
.venv\Scripts\python.exe -m game.main --offscreen 3440x1440 --shot foto.png --hud
```

## Mudar os padrões

Em `game\renderer.py`, procure a classe `Settings`: `density` (1.0 = 512 folhas por m²), `max_dist` (distância
da grama em metros), `wind` (força do vento), `height_scale` (altura da grama) e `exposure` (brilho).
