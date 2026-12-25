Computer checks of the three-spin proof (../three_spin_proof.pdf)

The proof reduces its statements to finitely many inequalities. The programs in this folder check them in interval
arithmetic, with rigorous error bounds, for four sets of couplings and for all couplings close to them. A second program in
ordinary floating-point arithmetic builds the full step at finite loss rates and compares.

Run them from this folder with Python 3.13 or 3.14. It takes about a minute:

  python3.13 -m venv .cert
  .cert/bin/python -m pip install -r certificate-requirements.txt
  .cert/bin/python verify_certificates.py --receipt verified.json

A run without an error message has passed every check. SHA256SUMS.txt lists the checksums of all files.
