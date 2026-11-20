# Revisão de texturas

Interface local (Angular 22 + PrimeNG) para revisar o pack gerado: uma grade com a **fonte** ao lado da **textura
gerada**, comparação ampliada e a opção de **regenerar com outra semente**.

## Como usar

```bash
scripts/run_review.sh          # API em :8765 + interface em http://127.0.0.1:4200
```

Ou separado:

```bash
.venv/bin/python scripts/review_server.py      # API local (usa o ComfyUI em :8189 para regenerar)
cd frontend && npm install && npm start        # interface; o proxy encaminha /api para a API
```

- **Grade**: filtros por categoria, estado (gerada/pendente) e busca pelo caminho; rolagem infinita: 48 texturas por vez, a próxima página carrega ao chegar perto do fim da lista, e as imagens só carregam quando entram na tela.
- **Comparar**: fonte à esquerda; à direita a textura atual e, quando existe candidata, um controle deslizante
  atual × candidata.
- **Regenerar**: sorteia uma semente nova (ou use a que digitar). O resultado é uma **candidata** gravada em
  `output/review_candidates/<semente>/`; o pack não muda até você **aceitar**. Aceitar copia a textura e os mapas
  PBR para o pack; descartar apaga a candidata.
- Texturas de interface (GUI) são só ampliadas, não usam semente, então não podem ser regeneradas.

A regeneração usa o mesmo pipeline do lote (prompt da categoria, contexto, correção de cor), mudando só a semente.
Ela entra na fila do mesmo ComfyUI: com o lote rodando, cada candidata leva cerca de um minuto.

## Licença do PrimeNG

O PrimeNG 22 é distribuído sob a PrimeUI License e mostra o aviso "Invalid PrimeUI License" sem uma chave. A licença
Community é gratuita para pessoas físicas e projetos open source sem fins comerciais (<https://primeui.dev/licenses>).
Com a chave em mãos, grave-a uma vez no navegador (ela fica só no seu `localStorage`, nunca no repositório):

```js
localStorage.setItem('primeui-license', '<sua chave>')
```

## Testes

```bash
npm test          # Vitest (ng test)
npm run build
```
