package com.example.orders.repository;

import com.example.orders.model.Customer;

public interface CustomerRepository {

    /** Returns the customer with the given id, or null if none exists. */
    Customer findById(Long id);

    void save(Customer customer);
}
