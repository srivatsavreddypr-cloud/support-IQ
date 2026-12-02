class TokenTrie:
    """Finite-language constrained decoding for exact evidence responses."""
    def __init__(self,sequences,eos):
        self.root={};self.eos=eos
        for sequence in sequences:
            node=self.root
            for token in sequence:node=node.setdefault(token,{})
    def allowed(self,prefix):
        node=self.root
        for token in prefix:
            if token not in node:raise ValueError('Generated token prefix escaped evidence grammar')
            node=node[token]
        return list(node) or [self.eos]
