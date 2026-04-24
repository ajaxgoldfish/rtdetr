from rfdetr import RFDETRSegSmall


def main():
    model = RFDETRSegSmall()

    model.train(
        dataset_dir="./dataset",
        epochs=100,
        batch_size=1,
        grad_accum_steps=16,
        lr=1e-4,
        device="cuda",
        output_dir="./output",
        progress_bar="tqdm",
        resume="./output/last.ckpt"
    )


if __name__ == "__main__":
    main()