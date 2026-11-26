"""Algoritmos de processamento de imagens implementados com NumPy.

Convenções usadas em todo o pacote:

* imagem em escala de cinza: ``ndarray`` de formato ``(M, N)`` e tipo ``uint8``;
* imagem colorida: ``ndarray`` de formato ``(M, N, 3)``, tipo ``uint8``, canais
  na ordem R, G, B;
* funções cujo resultado natural é real (filtros lineares, gradiente,
  Laplaciano, filtragem em frequência) devolvem ``float64`` sem saturar; a
  conversão para 8 bits é feita por ``util.to_uint8`` (saturação) ou
  ``util.rescale`` (ajuste de escala min-max);
* em imagens coloridas os filtros são aplicados a cada canal separadamente.

A notação segue Gonzalez & Woods, "Processamento Digital de Imagens".
"""
