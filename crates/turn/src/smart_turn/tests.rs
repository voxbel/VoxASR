use super::*;

#[test]
fn a_tick_past_the_batch_runs_in_batches_each_score_in_its_place() {
    let asks: Vec<f32> = (0..300).map(|i| i as f32 / 1000.0).collect();
    let mut runs = Vec::new();
    let scores = batched(&asks, |batch| {
        runs.push(batch.len());
        Ok::<_, ()>(batch.iter().map(|v| v * 2.0).collect())
    })
    .unwrap();
    assert_eq!(runs, [256, 44]);
    let want: Vec<f32> = asks.iter().map(|v| v * 2.0).collect();
    assert_eq!(scores, want);
}

#[test]
fn a_failed_batch_fails_the_call() {
    let asks = vec![0.0f32; 300];
    let mut runs = 0;
    let r = batched(&asks, |batch| {
        runs += 1;
        if runs == 2 {
            Err("second")
        } else {
            Ok(vec![0.0; batch.len()])
        }
    });
    assert_eq!(r, Err("second"));
}

#[test]
fn a_warm_size_past_the_batch_warms_as_scoring_runs_it() {
    assert_eq!(warm_batches(&[1, 2, 256]), [1, 2, 256]);
    assert_eq!(warm_batches(&[300]), [256, 44]);
    assert_eq!(warm_batches(&[512, 513]), [256, 256, 256, 256, 1]);
    assert_eq!(warm_batches(&[]), Vec::<usize>::new());
}
