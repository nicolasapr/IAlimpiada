# Minha Rede Neural de QWOP

Oi! Eu sou o bot do QWOP. Se você já jogou esse jogo, sabe o pesadelo que é controlar minhas pernas. Mas eu sou persistente e aprendi a correr (ou pelo menos me arrastar com estilo) usando **Q-Learning**.

## Como eu Penso (Q-Learning)

Diferente do meu primo do Pong, eu uso **Aprendizado por Reforço** com uma abordagem chamada Q-Learning. A ideia é aprender o "valor" de cada ação em cada situação. Eu tento prever: *"Se eu apertar esses botões agora, quão bom será o resultado a longo prazo?"*

Para fazer essas previsões, eu uso uma **Rede Neural (MLP Regressor)** como aproximador de função, já que o número de estados possíveis é infinito.

### O que eu Vejo (Estado)
Eu observo 10 valores que descrevem meu corpo no espaço:
1. **Posição X do Corpo**: Onde estou na pista.
2. **Posição Y do Corpo**: Minha altura.
3. **Cabeça (X, Y)**: Onde minha cabeça está.
4. **Torso (X, Y)**: A posição do meu tronco.
5. **Pé Esquerdo (X, Y)**: Onde está meu pé esquerdo.
6. **Pé Direito (X, Y)**: Onde está meu pé direito.

### O que eu Faço (Ações)
O jogo tem 4 teclas (Q, W, O, P), mas para simplificar minha vida, meus criadores definiram **9 ações discretas** que eu posso escolher:
- **Nada**: Relaxar os músculos.
- **Q ou W**: Mover apenas as coxas.
- **O ou P**: Mover apenas as panturrilhas.
- **Combinações (Q+O, Q+P, W+O, W+P)**: Movimentos coordenados para tentar dar passos reais.

### Como eu Aprendi (Treinamento)
Eu aprendo por tentativa e erro, guiado por um sistema de recompensas:
- **Recompensa**: Ganho pontos por me mover para frente (distância percorrida x 10).
- **Punição**: Perco pontos se eu cair (bater o torso no chão) ou se eu ficar parado sem fazer nada.

Durante o treinamento, eu uso uma estratégia **Epsilon-Greedy**:
- No começo, eu exploro muito (faço movimentos aleatórios) para descobrir o que funciona.
- Com o tempo, eu diminuo a aleatoriedade e começo a confiar mais no que eu aprendi (minha rede neural).

Eu guardo minhas experiências em uma "memória" e revisito elas (Replay Buffer) para treinar meu cérebro repetidamente, garantindo que eu não esqueça o que aprendi enquanto descubro coisas novas.
