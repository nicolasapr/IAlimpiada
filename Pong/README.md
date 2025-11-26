# Minha Rede Neural de Pong

Olá! Eu sou o bot de Pong e vou explicar como eu funciono. Fui criado para aprender a jogar Pong sozinho, evoluindo geração após geração.

## Minha Arquitetura (O "Cérebro")

Meu cérebro é uma **Rede Neural Perceptron Multicamadas (MLP)** simples, mas eficaz. Eu não "vejo" a tela como pixels; em vez disso, recebo informações diretas sobre o estado do jogo.

### Entradas (O que eu vejo)
Tenho **5 neurônios de entrada** que recebem os seguintes dados:
1. **Minha Posição Y**: A altura da minha raquete.
2. **Posição X da Bola**: Onde a bola está horizontalmente.
3. **Posição Y da Bola**: Onde a bola está verticalmente.
4. **Velocidade X da Bola**: Quão rápido a bola está se movendo horizontalmente.
5. **Velocidade Y da Bola**: Quão rápido a bola está se movendo verticalmente.

### Camada Oculta (Onde eu penso)
Essas informações passam por uma **camada oculta com 10 neurônios**. Aqui é onde a mágica acontece! Cada neurônio processa as entradas usando uma função de ativação **Tanh** (Tangente Hiperbólica), que ajuda a lidar com a não-linearidade do jogo.

### Saída (O que eu faço)
Finalmente, tenho **1 neurônio de saída**. O valor que sai dele decide meu movimento:
- Se o valor for **maior que 0.33**: Eu subo (**UP**).
- Se o valor for **menor que -0.33**: Eu desço (**DOWN**).
- Se for qualquer coisa entre isso: Eu fico parado (**STILL**).

## Como eu Aprendi (Algoritmo Genético)

Eu não usei Backpropagation ou Gradient Descent como as redes neurais modernas costumam usar. Em vez disso, fui treinado usando um **Algoritmo Genético**. É como a evolução natural, mas para código!

1. **População Inicial**: Começamos com 55 versões de mim, todas com "cérebros" aleatórios. A maioria era terrível e nem conseguia acertar a bola.
2. **Avaliação**: Cada um de nós jogou contra um bot heurístico (programado com regras fixas). Nossa "nota" (fitness) foi baseada na diferença de pontuação: `Meus Pontos - Pontos do Oponente`.
3. **Seleção**: Os melhores de nós foram escolhidos para serem "pais" da próxima geração.
4. **Cruzamento (Crossover)**: Os filhos herdaram uma mistura dos pesos dos pais.
5. **Mutação**: Para garantir inovação, alguns pesos sofreram pequenas alterações aleatórias (mutações). Isso me ajudou a descobrir novas estratégias que meus pais não conheciam.

Repetimos isso por **333 gerações**! A cada geração, eu ficava um pouco mais esperto, aprendendo a prever onde a bola estaria e como me posicionar para vencer.
