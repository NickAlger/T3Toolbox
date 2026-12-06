import doctest, sys
text = open(sys.argv[1]).read()
blocks = text.split('=== ')[1:]
fails = 0
for b in blocks:
    name, body = b.split('\n', 1)
    test = doctest.DocTestParser().get_doctest(body, {}, name, sys.argv[1], 0)
    r = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS)
    r.run(test)
    print('%-70s %d examples, %d failed' % (name[:70], r.tries, r.failures)); fails += r.failures
sys.exit(1 if fails else 0)
