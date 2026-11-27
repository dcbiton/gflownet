from typing import List, Optional, Union

import torch
from torchtyping import TensorType

from gflownet.proxy.base import Proxy
from gflownet.utils.common import tfloat

from sentence_transformers import SentenceTransformer


class Translation(Proxy):
    def __init__(
        self,
        source: str,
        references: Optional[List[str]] = None,
        encoder: str = "sentence-transformers/LaBSE",
        anchor: str = "source",  # "source", "references" or "both"
        token_separator: str = "",  # "" for letter tokens, " " for word tokens
        space_token: Optional[str] = None,  # e.g. "_" if the env's space is not " "
        vocabulary: Optional[Union[str, List[str]]] = None,  # word list or path; others score 0
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.source = source
        self.references = references or []
        self.anchor = anchor
        self.token_separator = token_separator
        self.space_token = space_token
        self.pad_token = None  # set by setup(env)
        self.idx2token = None
        if isinstance(vocabulary, str):  # path to a text file, one word per line
            with open(vocabulary) as f:
                vocabulary = [line.strip() for line in f if line.strip()]
        self.vocabulary = {w.lower() for w in vocabulary} if vocabulary else None
        self.encoder = SentenceTransformer(encoder, device=str(self.device))
        self.anchor_embeddings = self._embed(self._anchor_texts())

    def setup(self, env=None):
        # getattr: composite envs (e.g. a Sentence of Word subenvs) have no
        # idx2token / pad_token and pass sentences to the proxy as strings instead
        if env:
            self.idx2token = getattr(env, "idx2token", None)
            self.pad_token = getattr(env, "pad_token", None)

    def __call__(
        self, states: Union[List[str], List[List[str]], TensorType["batch", "state_dim"]]
    ) -> TensorType["batch"]:
        """
        Args
        ----
        states : tensor or list
            If a tensor: a batch of states, each row being the token indices of a
            sentence, including padding.
            If a list: each entry is either a string or a list of string tokens.

        Returns
        -------
        A vector with the shifted cosine (cos + 1, in [0, 2]) of each sentence.
        """
        sentences = [self._to_string(s) for s in self._to_token_lists(states)]
        embeddings = self._embed(sentences)  # (batch, dim), L2-normalised
        cos = embeddings @ self.anchor_embeddings.T  # (batch, n_anchors)
        if self.anchor == "both" and self.references:
            cos = torch.stack([cos[:, 0], cos[:, 1:].max(dim=1).values]).mean(0)
        else:
            cos = cos.max(dim=1).values
        if self.vocabulary is not None:
            # letter-level generation can spell gibberish that still embeds close to
            # the source; give the minimum cosine (-1) to any sentence containing a
            # word not in the vocabulary, so it scores 0 after the shift
            valid = torch.tensor(
                [all(w in self.vocabulary for w in s.lower().split()) for s in sentences],
                device=cos.device,
            )
            cos = torch.where(valid, cos, torch.full_like(cos, -1.0))
        score = cos + 1.0  # shift [-1, 1] -> [0, 2]
        return tfloat(score, device=self.device, float_type=self.float)

    def _anchor_texts(self) -> List[str]:
        if self.anchor == "source":
            return [self.source]
        if self.anchor == "references":
            return self.references
        return [self.source] + self.references

    def _embed(self, texts: List[str]) -> torch.Tensor:
        return self.encoder.encode(
            texts, convert_to_tensor=True, normalize_embeddings=True
        ).to(self.device)

    def _to_token_lists(self, states) -> List[List[str]]:
        if torch.is_tensor(states):
            return [[self.idx2token[idx] for idx in row.tolist()] for row in states]
        if isinstance(states, list):
            token_lists = []
            for s in states:
                if not isinstance(s, str):
                    token_lists.append(list(s))  # already a list of tokens
                elif self.token_separator:
                    token_lists.append(s.split(self.token_separator))
                else:
                    token_lists.append(list(s))  # string of letters
            return token_lists
        raise NotImplementedError(
            "The translation proxy only supports a tensor of token indices or a list "
            "of strings / lists of string tokens"
        )

    def _to_string(self, tokens: List[str]) -> str:
        if self.pad_token is not None and self.pad_token in tokens:
            tokens = tokens[: tokens.index(self.pad_token)]
        if self.space_token is not None:
            tokens = [" " if t == self.space_token else t for t in tokens]
        return self.token_separator.join(tokens)