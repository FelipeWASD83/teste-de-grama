# CLAUDE.md: teste-de-grama

Laboratório de grama (pedido dele em 03/12/2026): um campo aberto cheio de grama para **testar técnicas de grama leve
e bonita** (instancing, LOD, culling) e levar a receita para outros projetos. Sem objetivo de jogo. Python 3.13 +
pyglet 2.1 (só janela, entrada e texto; GL 4.6 cru por ctypes) + numpy num `.venv`. Código em inglês, texto da tela
em português. Versão em `version.json` e no topo do `CHANGELOG.md` (andam juntos).

Não tem atualizador nem atalho no Menu Iniciar de propósito: é bancada de teste, não app de uso. Se virar app, aplicar
as regras da pasta (modelo: `agulha-nos-pregos`).

## Como funciona (a receita para levar)

Tudo em `game/shaders.py` (GLSL) e `game/renderer.py` (a ordem das passadas). **Nada de folha fica guardado**: uma
folha é só (tile, índice); posição, altura, giro, largura e cor saem de um hash PCG desse par (`world.py` explica).

1. `CULL_TILES`: uma thread por tile de 2 m (512 x 512 tiles). Descarta por distância e por frustum (AABB), calcula
   quantas folhas o tile mantém pela distância ao ponto mais perto dele e põe o tile numa lista. O tamanho da lista é
   o `ctrl[0]`, que também é o tamanho do dispatch indireto da passada seguinte.
2. `CULL_BLADES`: um workgroup por tile que sobrou (`glDispatchComputeIndirect`). Refaz cada folha, descarta por
   distância, por **rank de afinamento** e por esfera contra o frustum, escolhe o LOD de malha e acrescenta na lista
   daquele LOD. Um `atomicAdd` global por workgroup e LOD (contadores em memória compartilhada), não por folha.
3. `FINALIZE`: limita as contagens à capacidade (`CAP` = 3 milhões por LOD) e guarda a contagem real em `ctrl[17..19]`.
4. Um `glMultiDrawArraysIndirect` desenha os três LODs. **Sem vertex buffer**: o vertex shader monta a folha pelo
   `gl_VertexID` (tira de triângulos: pares esquerda/direita e a ponta por último) e lê 16 bytes de instância
   (posição + semente). LODs: 11, 5 e 3 vértices.

**Afinamento por distância sem pulo:** cada folha tem um rank `(i + 0.5) / NMAX` e sobrevive se `rank < keep(d)`,
com `keep(d) = (lodNear / d) ^ falloff`. Como o tile guarda os primeiros índices, a folha que existe a 40 m é a mesma
que você vê a 10 m. As que sobram ficam mais largas (`keep^-0.6`, máximo 20x) pra o campo manter a massa. A partir do
`max_dist` o **chão pinta a média da grama** (`GROUND_FS`, mesma função de cor `grassAlbedo`), então não aparece borda.

Outros detalhes: Z reverso com far infinito (`camera.py`, `glClipControl`), MSAA 4x num FBO próprio resolvido para a
janela ou para uma textura, vento (onda + ruído + tremor por folha), grama que se abre perto da câmera, folha mais
larga quando vista de lado (parece mais cheia), translucidez contra o sol, sombra de nuvem no campo pelo mesmo plano
de nuvens do céu, timers de GPU (`GL_TIME_ELAPSED`, lidos com 2 quadros de atraso, sem travar).

## Números (medidos em 03/12/2026, 3440x1440, RTX 5070, MSAA 4x, sem jogo aberto mas com o Windows usando a GPU)

`python -m game.main --offscreen 3440x1440 --bench --measure 4` (saída em `data/bench-3440x1440.txt`, fora do git):

| Caso | Mediana | GPU grama | Triângulos |
|---|---|---|---|
| campo todo (250 m, 512/m²), tudo ligado | 3,40 ms (294 fps) | 2,07 ms | 1,36 M |
| mesma coisa a 400 m | 3,48 ms (287 fps) | 2,14 ms | 1,48 M |
| 60 m, densidade 0,3, tudo ligado | 2,23 ms (448 fps) | 1,03 ms | 0,33 M |
| 60 m, sem frustum culling | 2,30 ms (434 fps) | 1,07 ms | 1,00 M |
| 60 m, sem LOD | 3,23 ms (310 fps) | 1,93 ms | 4,8 M |
| 60 m, força bruta (nada ligado) | 3,89 ms (257 fps) | 2,51 ms | 15,6 M |

Leitura honesta: **o LOD é a técnica que mais poupa** (15x menos triângulos). O frustum culling quase não muda o
tempo de GPU aqui (a placa descarta triângulo fora da tela quase de graça), mas corta o trabalho de vértice e é ele
que impede o custo de crescer com o campo todo em volta; ele pesa mais em placa fraca. A mediana é maior que a soma da
GPU porque o laço mede com `glFinish` e o Python gasta ~1 ms por quadro. p95 ficou em ~7 ms (outros apps usando a
placa). Pior caso testado ainda passa do mínimo de 60 fps da pasta com folga enorme: dá para subir densidade, folha
mais cara ou mais efeito.

## Testes

- Lógica e GPU escondidas: `.venv\Scripts\python.exe -m unittest discover -s tests -t .` (culling, LOD, densidade,
  determinismo, limite de buffer, imagem de céu azul sobre campo verde, resolve sem erro de GL).
- Foto: `--offscreen 3440x1440 --shot x.png [--hud] [--pos X,Z] [--eye M] [--yaw G] [--pitch G] [--time S]
  [--set density=1.0,frustum=0]` (qualquer campo de `Settings`).
- **Só escondido, nunca janela** (regra dele para jogos). O caminho de janela de verdade (`play.bat`) **não foi aberto
  por mim**: o que ele usa a mais que o escondido é criar a janela em tela cheia, mouse preso, `set_vsync` e o blit
  para o framebuffer 0 (esse último é coberto por um teste).

## Armadilhas

- O compilador GLSL da NVIDIA recusou `ctrl[5u + 4u * k]` num laço (erro C5025 "lvalue too complex"): o
  `FINALIZE` está desenrolado à mão. Não voltar para laço.
- `world.terrain_height` (Python) e `terrainH` (GLSL) precisam ser a mesma fórmula; mexeu em um, mexe no outro. Os
  limites de inclinação (margem de 0,45 m nos AABBs) dependem de a inclinação ficar abaixo de ~0,2.
- `NMAX` x 512 x 512 tiles cabe em 18 + 12 bits do `Tiles` (tile id + contagem); mudar `GRID` para mais de 512 estoura.
- A GPU escolhida é a que o Windows entrega ao OpenGL (a RTX). Conferir `nvidia-smi` antes de medir fps.

## Por que OpenGL e não Vulkan

A regra da pasta prefere Vulkan em jogo. Em Python, Vulkan exige o pacote `vulkan` (cffi com extensão nativa, que
muda sem aviso); o pyglet é ctypes puro e é o caminho da `pedreira` e da `agulha-nos-pregos`. A parte que importa
aqui (compute de culling, desenho indireto, vertex pulling) é a mesma ideia em Vulkan; ao levar para um projeto em
Unreal, tratar este código como a receita e não como código para copiar.
