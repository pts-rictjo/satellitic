{ pkgs ? import <nixpkgs> {} }:

let
  python = pkgs.python313;

  pyPkgs = python.pkgs.overrideScope (self: super: {

    satellitic = (super.buildPythonPackage rec {
      pname = "satellitic-local";
      version = "0.1.40+local";
      format = "pyproject";
      src = pkgs.lib.cleanSource /opt/storage/codes/satellitic_development/satellitic;
      nativeBuildInputs = with super; [ hatchling ];
      propagatedBuildInputs = with super; [
        numpy pandas jax sgp4 vispy astropy matplotlib requests pyqt5
      ];
      doCheck = false;
      pythonImportsCheck = [ "satellitic_local" ];
    }).overrideAttrs (old: {
      postInstall = (old.postInstall or "") + ''
        site="$out/${python.sitePackages}"
        mv "$site/satellitic" "$site/satellitic_local"
        # Rewrite absolute self-imports to the new name so satellitic_local
        # does not silently pull in submodules from the PyPI satellitic.
        grep -rl --include='*.py' 'satellitic' "$site/satellitic_local" \
          | xargs -r sed -i -E \
            's/\bfrom satellitic\b/from satellitic_local/g; s/\bimport satellitic\b/import satellitic_local/g'
      '';
    });

    #satellitic = super.buildPythonPackage rec {
    #  pname = "satellitic";
    #  version = "0.1.30";
    #  format = "pyproject";
    #
    #  src = super.fetchPypi {
    #    inherit pname version;
    #    sha256 = "aVn0QS1VBp/iRV9aHzqb+FX/UC3yoVopJlXtRYqh4yY=";
    #  };
    #
    #  nativeBuildInputs = with super; [
    #    hatchling
    #  ];
    #
    #  propagatedBuildInputs = with super; [
    #    numpy
    #    pandas
    #    jax
    #    sgp4
    #    vispy
    #    astropy
    #    matplotlib
    #    requests
    #    pyqt5
    #  ];
    #
    #  pythonImportsCheck = [ "satellitic" ];
    #};

    impetuous = super.buildPythonPackage rec {
      pname = "impetuous-gfa";
      version = "0.101.15";
      format = "pyproject";

      src = super.fetchPypi {
        inherit pname version;
        sha256 = "tE1ktjJzAZXw0LfGMz5IR9nFrXyDnbMZh0emA0N7L74=";
      };

      nativeBuildInputs = with super; [
        setuptools
        wheel
      ];

      propagatedBuildInputs = with super; [
        numpy
        pandas
        scipy
        scikit-learn
        statsmodels
      ];
    };

    miepython = super.buildPythonPackage rec {
      pname = "miepython";
      version = "3.0.2";
      format = "pyproject";

      src = super.fetchPypi {
        inherit pname version;
        sha256 = "II7Ool1CJBZQ5pRxc4cWlfxn5EkyYFReUZnKhf/XvJo=";
      };

      nativeBuildInputs = with super; [
        setuptools
        wheel
      ];

      propagatedBuildInputs = with super; [
        numpy
        scipy
        numba
        matplotlib
      ];
    };
  });

  pythonEnv = python.withPackages (ps: with ps; [
    pip
    ipython

    build
    twine

    numpy
    pandas
    scipy
    numba
    scikit-learn
    statsmodels

    jax
    sgp4
    vispy
    astropy
    pyqt5

    pyPkgs.satellitic

    pyPkgs.impetuous
    pyPkgs.miepython
  ]);

in pkgs.mkShell {
  name = "satellitic-dev-shell";

  buildInputs = [
    pythonEnv
  ];

  shellHook = ''
  export PYTHONNOUSERSITE=1

  echo "🚀 satellitic dev shell"
  echo "Python: $(python --version)"
  python - <<EOF
import satellitic_local
print("satellitic_local:", satellitic_local.__version__, satellitic_local.__file__)
import satellitic_local.constants, satellitic_local.iotools, satellitic_local.main_simulator
print("submodules import OK")
EOF
  '';
}
