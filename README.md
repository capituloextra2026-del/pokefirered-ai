# pokefirered-ai

IA de aprendizado por reforço (**PPO em PyTorch + CUDA**) que aprende a jogar o port nativo de **Pokémon FireRed (Rev 1 PT-BR)**, com currículo em estágios e **painel web local em tempo real** (tela do melhor agente, grafo de neurônios com ativações reais, probabilidades das ações, curvas de treino, mapa de exploração e ranking).

> **Aviso Legal:** Projeto de pesquisa/estudo em RL. Nenhuma ROM comercial (`.gba`) ou BIOS é distribuída aqui.

## Como rodar

```powershell
# 1. Testes unitários (protocolo, recompensas, GAE, PPO)
python -m pytest pokeai/tests -q

# 2. Treinar Estágio 1 + abrir painel web em http://127.0.0.1:8765
python -m pokeai.train --stage 1 --envs 6 --port 8765
```
