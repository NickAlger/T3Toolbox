"""K6 part R, step 6: ``t3toolbox/backend/sampling_steps.py``, the three dead nested copies (K6_DESIGN_NOTE.md §2.6,
D8; ``k6/dead_copies.py``).

``H_tilde_step`` holds a copy of ``xi_dot_step``, ``H_tilde_dot_step`` of ``eta_top_step``, ``H_readout_step`` of
``xi_gather_step``, each under a copy of its section's banner comment, after the function's ``if keep_W: return``
block: executed with ``keep_W=False`` (binding a local name), never read. Each is deleted from its banner to the line
before the function's final ``return`` (the prototype's ``proto_edit_R.steps``, each boundary asserted once).

    python3 -B stepR6_sampling_steps.py TREE
"""
import sys

from _edit import Files

F = Files(sys.argv[1])
P = 't3toolbox/backend/sampling_steps.py'
text = F[P]
for start, end in (
        ('\n\n    ###############################################\n    ########    The dot grade (5.2)    ############\n',
         '    return (contractions.jet_contract(\'PWKCa,PWCi,PWCb->KCaib\', mu_tilde_PWCa, xi_PWCi, nu_PWCb,'),
        ('\n\n    #####################################################\n    ########    The adjoint of apply (5.3)    ###########\n',
         '    return (contractions.jet_contract(\'PWKCa,PWCi,PWCb->KCaib\', mu_tilde_dot_PWKCa, xi_PWCi, nu_PWCb,'),
        ('\n\n    #####################################################\n    ########    The entries kind\'s leaf (5.1, 6)    #####\n',
         '    return contractions.jet_contract(\'PWCa,PWCi,PWKCb->KCaib\', mu_PWCa, xi_PWCi, nu_PWKCb,')):
    assert text.count(start) == 1 and text.count(end) == 1, (start, end)
    i, j = text.index(start), text.index(end)
    assert i < j
    text = text[:i] + '\n' + text[j:]
F[P] = text
F.write()
